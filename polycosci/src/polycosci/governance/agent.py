"""Asks an LLM for a search card."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

from pydantic import ValidationError

from .contracts import (
    CardProvenance,
    CertificateStatus,
    ClaimSpec,
    SearchProgramCard,
)
from .provenance import canonical_hash

if TYPE_CHECKING:  # pragma: no cover
    from .task_spec import TaskSpec

__all__ = [
    "LLMClient",
    "RoundFeedback",
    "SearchStrategist",
    "SearchStrategistError",
    "build_prompt",
]


@dataclass(frozen=True)
class RoundFeedback:
    """Counts from one finished round."""

    round: int
    card_summary: str
    status_counts: dict[str, int] = field(default_factory=dict)
    n_frozen: int = 0
    n_infra_failure: int = 0


# Statuses that may be counted
_ALLOWED_STATUS_KEYS = frozenset(
    s.value for s in CertificateStatus if s is not CertificateStatus.INFRA_FAILURE
)


def _is_nonneg_count(value: object) -> bool:
    """True if the value is a count."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _assert_feedback_aggregate_only(prior_rounds: Sequence[RoundFeedback]) -> None:
    """Check that the feedback holds only counts."""
    for fb in prior_rounds:
        for name, value in (
            ("round", fb.round),
            ("n_frozen", fb.n_frozen),
            ("n_infra_failure", fb.n_infra_failure),
        ):
            if not _is_nonneg_count(value):
                raise SearchStrategistError(
                    f"cross-round feedback violation: {name} is {value!r} "
                    f"({type(value).__name__}), not a non-negative int COUNT; a "
                    "float/str/bool could carry a per-candidate kappa value into "
                    "the prompt"
                )
        for key, count in fb.status_counts.items():
            if key not in _ALLOWED_STATUS_KEYS:
                raise SearchStrategistError(
                    "cross-round feedback violation: status_counts key "
                    f"{key!r} is not a known certified status "
                    f"(allowed: {sorted(_ALLOWED_STATUS_KEYS)}); a free-form key "
                    "is a value channel and is refused"
                )
            if not _is_nonneg_count(count):
                raise SearchStrategistError(
                    "cross-round feedback violation: status_counts value for "
                    f"{key!r} is {count!r} ({type(count).__name__}), not a "
                    "non-negative int COUNT; a float/str could carry a "
                    "per-candidate kappa value"
                )
        # No more counts than sealed candidates
        accounted = sum(fb.status_counts.values()) + fb.n_infra_failure
        if accounted > fb.n_frozen:
            raise SearchStrategistError(
                "cross-round feedback violation: status_counts + n_infra_failure "
                f"({accounted}) exceeds n_frozen ({fb.n_frozen}); a round "
                "cannot have more verdicts and failures than frozen candidates"
            )


# Words that must not appear in the metadata
_FORBIDDEN_TRUTH_TOKENS = (
    "kappa",
    "truth",
    "labels",
    "property_value",
    "measured",
    "target_value",
    "y_true",
)


class SearchStrategistError(Exception):
    """The answer of the LLM cannot be used."""


@runtime_checkable
class LLMClient(Protocol):
    """The LLM: takes a prompt and returns text."""

    def complete(self, prompt: str) -> str: ...


def _format_constraint_windows(claim_spec: ClaimSpec) -> str:
    """Write the constraint windows for the prompt."""
    if not claim_spec.constraints:
        return "  (none — primary objective only)"
    lines = [
        f"  - {w.property} must lie in [{w.low}, {w.high}] {w.unit}"
        for w in claim_spec.constraints
    ]
    return "\n".join(lines)


def _format_metadata_block(title: str, meta: dict) -> str:
    """Write a dict as sorted JSON for the prompt."""
    body = json.dumps(meta, sort_keys=True, default=str, indent=2)
    return f"{title}:\n{body}"


def _format_prior_rounds_block(prior_rounds: Sequence[RoundFeedback]) -> str:
    """Write the results of earlier rounds for the prompt."""
    lines = [_section("prior_header")]
    for fb in prior_rounds:
        counts = ", ".join(
            f"{status}={count}" for status, count in sorted(fb.status_counts.items())
        )
        lines.append(
            f"  - round {fb.round}: {fb.n_frozen} frozen -> {{{counts}}}, "
            f"infra_failure={fb.n_infra_failure}"
        )
    return "\n".join(lines)


# File with the prompt text
_PROMPT_TEMPLATE_PATH = Path(__file__).parent / "SEARCH_STRATEGIST.md"

# Start of a section in the prompt file
_SECTION_MARKER = "### SECTION: "

# Placeholder for the name of the library
_UNIVERSE_NAME_PLACEHOLDER = "$universe_name"


@lru_cache(maxsize=1)
def _load_prompt_template() -> str:
    """Read the prompt file."""
    return _PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _prompt_sections() -> dict[str, str]:
    """Split the prompt file into its sections."""
    sections: dict[str, str] = {}
    current: str | None = None
    body: list[str] = []
    for line in _load_prompt_template().splitlines(keepends=True):
        if line.startswith(_SECTION_MARKER):
            if current is not None:
                sections[current] = "".join(body).strip("\r\n")
            current = line[len(_SECTION_MARKER) :].strip()
            body = []
        elif current is not None:
            body.append(line)
    if current is not None:
        sections[current] = "".join(body).strip("\r\n")
    return sections


def _section(name: str, *, universe_name: str | None = None) -> str:
    """One section, with the library name filled in."""
    text = _prompt_sections()[name]
    if universe_name is not None:
        text = text.replace(_UNIVERSE_NAME_PLACEHOLDER, universe_name)
    return text


def build_prompt(
    claim_spec: ClaimSpec,
    gnn_map_meta: dict,
    universe_schema: dict,
    prior_rounds: Sequence[RoundFeedback] | None = None,
    *,
    intent_note: str | None = None,
) -> str:
    """Build the prompt."""
    # Objective and windows
    constraints_block = _format_constraint_windows(claim_spec)
    objective_line = (
        f"Objective: {claim_spec.objective.value} the primary property "
        f"'{claim_spec.property}' (target {claim_spec.threshold} "
        f"{claim_spec.unit}, boundary band +/-{claim_spec.boundary_band})."
    )
    # Name of the library
    universe_name = str(universe_schema.get("name") or "the candidate universe")
    boundary_line = _section("boundary", universe_name=universe_name)

    # Earlier rounds, if any
    prior_block: list[str] = []
    if prior_rounds:
        _assert_feedback_aggregate_only(prior_rounds)
        prior_block = [_format_prior_rounds_block(prior_rounds)]

    # Note from the user, if any
    intent_block: list[str] = []
    if intent_note and intent_note.strip():
        intent_block = [f"{_section('intent_label')}\n  {intent_note.strip()}"]

    # Put the sections together
    return "\n\n".join(
        [
            _section("opening", universe_name=universe_name),
            objective_line,
            _section("constraints_header") + "\n" + constraints_block,
            boundary_line,
            *intent_block,
            _format_metadata_block(_section("gnn_metadata_title"), gnn_map_meta),
            _format_metadata_block(_section("universe_schema_title"), universe_schema),
            *prior_block,
            _section("return_instruction"),
        ]
    )


def _assert_truth_free(meta: dict, *, source: str) -> None:
    """Refuse metadata with measured values."""
    _walk_truth_free(meta, source=source)


def _walk_truth_free(node: object, *, source: str) -> None:
    """Check all keys, also nested ones."""
    if isinstance(node, dict):
        for key, value in node.items():
            lowered = str(key).lower()
            if any(token in lowered for token in _FORBIDDEN_TRUTH_TOKENS):
                raise SearchStrategistError(
                    f"blindness violation: {source} carries truth-bearing key "
                    f"'{key}'; the Search-Strategist is blind to property/kappa "
                    "ground truth and must not receive it"
                )
            _walk_truth_free(value, source=source)
    elif isinstance(node, (list, tuple, set, frozenset)):
        for item in node:
            _walk_truth_free(item, source=source)


def _extract_json_object(raw: str) -> str:
    """Find the JSON object in the answer."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]
    return raw


class SearchStrategist:
    """Asks the LLM for a search card and checks it."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        llm_model: str,
        max_retries: int = 3,
    ) -> None:
        self._llm_client = llm_client
        self._llm_model = llm_model
        self._max_retries = max(1, max_retries)

    def propose(
        self,
        *,
        claim_spec: ClaimSpec,
        gnn_map_meta: dict,
        universe_schema: dict,
        prior_rounds: Sequence[RoundFeedback] | None = None,
        intent_note: str | None = None,
    ) -> SearchProgramCard:
        """Return one valid search card."""
        # (1) Refuse measured values
        _assert_truth_free(gnn_map_meta, source="gnn_map_meta")
        _assert_truth_free(universe_schema, source="universe_schema")

        # (2) Build the prompt
        prompt = build_prompt(
            claim_spec,
            gnn_map_meta,
            universe_schema,
            prior_rounds,
            intent_note=intent_note,
        )

        # (3) Ask the LLM, and try again after an error
        from .llm_cli import LLMCLIError

        for attempt in range(self._max_retries):
            is_last = attempt == self._max_retries - 1
            try:
                raw_output = self._llm_client.complete(prompt)
                return self._card_from_output(prompt, raw_output)
            except LLMCLIError:
                # Raise the last error
                if is_last:
                    raise
            except json.JSONDecodeError as exc:
                if is_last:
                    raise SearchStrategistError(
                        "Search-Strategist output is not valid JSON after "
                        f"{self._max_retries} attempt(s); refusing to fabricate "
                        f"a card. Underlying error: {exc}"
                    ) from exc
            except (ValidationError, SearchStrategistError):
                if is_last:
                    raise
        raise SearchStrategistError("unreachable: retry loop exhausted")

    def propose_from_task(
        self,
        task_spec: "TaskSpec",
        *,
        gnn_map_meta: dict,
        universe_schema: dict,
        prior_rounds: Sequence[RoundFeedback] | None = None,
    ) -> SearchProgramCard:
        """Build a card from a ``TaskSpec``."""
        claim_spec = task_spec.claim_spec
        if claim_spec is None:
            raise SearchStrategistError(
                "propose_from_task requires task_spec.claim_spec for a search task: "
                f"task_kind={task_spec.task_kind.value!r} has claim_spec=None, so "
                "there is no objective to search toward. The Search-Strategist will "
                "NOT make up a ClaimSpec."
            )
        # The goal goes into the prompt as a note
        intent_note = task_spec.natural_language_goal or None
        return self.propose(
            claim_spec=claim_spec,
            gnn_map_meta=gnn_map_meta,
            universe_schema=universe_schema,
            prior_rounds=prior_rounds,
            intent_note=intent_note,
        )

    def _card_from_output(self, prompt: str, raw_output: str) -> SearchProgramCard:
        """Turn one answer into a card."""
        payload = json.loads(_extract_json_object(raw_output))
        if not isinstance(payload, dict):
            raise SearchStrategistError(
                "Search-Strategist output parsed to a "
                f"{type(payload).__name__}, not a JSON object; a "
                "SearchProgramCard requires a JSON object."
            )
        card_fields = {k: v for k, v in payload.items() if k != "provenance"}
        provenance = CardProvenance(
            llm_model=self._llm_model,
            prompt_hash=canonical_hash(prompt),
            output_hash=canonical_hash(raw_output),
        )
        return SearchProgramCard(provenance=provenance, **card_fields)
