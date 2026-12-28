"""Describes the tools and records every call."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

from .provenance import canonical_hash

__all__ = [
    "CERTIFIER_TOOL_NAME",
    "RESERVED_NON_TOOL_NAMES",
    "ToolCallStatus",
    "ToolSpec",
    "ToolCallRecord",
    "ToolCallResult",
    "ToolRegistry",
    "record_tool_call",
    "build_default_registry",
    "RESOLVE_TOOLSPEC",
    "RESOLVE_COUNT_TOOLSPEC",
    "GENERATE_TOOLSPEC",
    "CANDIDATE_ELIGIBILITY_TOOLSPEC",
    "GNN_SCREEN_TOOLSPEC",
    "ADEPT_ORACLE_TOOLSPEC",
    "CERTIFY_ROUND_TOOLSPEC",
    "UNSEAL_ROUND_TOOLSPEC",
    "EXPERT_SELECT_TOOLSPEC",
]

# Names that no tool may have
CERTIFIER_TOOL_NAME = "certify"
RESERVED_NON_TOOL_NAMES = frozenset(
    {"certify", "certifier", "certify_claim", "certificate", "adjudicate"}
)


def _canonical_name(name: str) -> str:
    """Normalize a tool name for comparison."""
    stripped_format = "".join(ch for ch in name if unicodedata.category(ch) != "Cf")
    return unicodedata.normalize("NFKC", stripped_format).strip().lower()


def _is_reserved_name(name: object) -> bool:
    """True if the name may not be used for a tool."""
    if not isinstance(name, str):
        return False
    if not name.isascii():
        return True
    return _canonical_name(name) in RESERVED_NON_TOOL_NAMES


class ToolCallStatus(str, Enum):
    """Result of a tool call."""

    OK = "ok"
    FAILED = "failed"


class ToolSpec(BaseModel):
    """Name, input, and output of a tool."""

    model_config = {"frozen": True}

    name: str = Field(description="Unique tool id (e.g. 'resolve').")
    description: str = Field(description="One-line statement of what the tool does.")
    input_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="Typed input contract (contracts model names / shapes).",
    )
    output_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="Typed output contract (contracts model names / shapes).",
    )
    version: str = Field(default="1", description="Tool contract version.")

    @field_validator("name")
    @classmethod
    def _name_is_ascii_and_not_reserved(cls, v: str) -> str:
        # Only ASCII names
        if not v.isascii():
            raise ValueError(
                f"{v!r} is not a valid tool name: tool names must be ASCII-only. "
                "A non-ASCII name (e.g. a Cyrillic/Greek homoglyph of 'certify') "
                "could impersonate a reserved adjudicator name on the surface; the "
                "ASCII rule blocks every such homoglyph (all real tools are ASCII)."
            )
        # No reserved names
        if _is_reserved_name(v):
            raise ValueError(
                f"{v!r} is a reserved non-tool name: the certifier is the "
                "deterministic adjudicator over artifacts, NEVER an action tool. "
                "No ToolSpec — and thus no ToolCallRecord — "
                "may carry it, under any casing."
            )
        return v

    @field_validator("input_schema", "output_schema")
    @classmethod
    def _freeze_schema(cls, v: dict[str, Any]) -> MappingProxyType:
        # Read-only copy
        return MappingProxyType(dict(v))


class ToolCallRecord(BaseModel):
    """The record of one tool call."""

    model_config = {"frozen": True}

    tool_name: str
    tool_version: str
    input_sha256: str
    output_sha256: str
    status: ToolCallStatus
    error: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True)
class ToolCallResult:
    """The output of a call and its record."""

    output: Any
    record: ToolCallRecord


def _to_jsonable(obj: Any) -> Any:
    """Turn models and containers into plain JSON values."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        # Keys must be text
        for key in obj:
            if not isinstance(key, str):
                raise TypeError(
                    f"non-string dict key {key!r} is not a valid contract payload "
                    "(JSON would collapse it onto its string form, colliding hashes)"
                )
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj


def record_tool_call(
    *,
    spec: ToolSpec,
    inputs: Any,
    run: Callable[[], Any],
    timestamp: str | None = None,
) -> ToolCallResult:
    """Run a tool and record the call."""
    def _failed(input_sha: str, reason: str) -> ToolCallResult:
        return ToolCallResult(
            output=None,
            record=ToolCallRecord(
                tool_name=spec.name,
                tool_version=spec.version,
                input_sha256=input_sha,
                output_sha256="",
                status=ToolCallStatus.FAILED,
                error=reason,
                timestamp=timestamp,
            ),
        )

    # No reserved names
    if _is_reserved_name(spec.name):
        return _failed(
            "",
            f"refusing to record a tool call for reserved non-tool name "
            f"{spec.name!r}: the certifier is the adjudicator, never a tool.",
        )

    # Hash the input first
    try:
        input_sha256 = canonical_hash(_to_jsonable(inputs))
    except Exception as exc:  # noqa: BLE001
        return _failed("", f"input not canonical-hashable: {type(exc).__name__}: {exc}")

    try:
        output = run()
    except Exception as exc:  # noqa: BLE001
        return _failed(input_sha256, f"{type(exc).__name__}: {exc}")

    # Hash the output
    try:
        output_sha256 = canonical_hash(_to_jsonable(output))
    except Exception as exc:  # noqa: BLE001
        return _failed(
            input_sha256,
            "tool ran but its output is not canonical-hashable, so no provenance "
            f"hash could be recorded: {type(exc).__name__}: {exc}",
        )

    return ToolCallResult(
        output=output,
        record=ToolCallRecord(
            tool_name=spec.name,
            tool_version=spec.version,
            input_sha256=input_sha256,
            output_sha256=output_sha256,
            status=ToolCallStatus.OK,
            error=None,
            timestamp=timestamp,
        ),
    )


class ToolRegistry:
    """The list of tools."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if _is_reserved_name(spec.name):
            raise ValueError(
                f"{spec.name!r} is a reserved non-tool name: the certifier is the "
                "deterministic adjudicator over artifacts, NOT an action tool. "
                "This name check is only an extra guard — the real "
                "guarantee is that the certifier function is never wrapped as a tool."
            )
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return sorted(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._specs


# ---------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------
RESOLVE_TOOLSPEC = ToolSpec(
    name="resolve",
    description=(
        "Replay a SearchProgramCard's selection over the candidate universe -> "
        "CandidateRecords (deterministic structural substructure + label filter). "
        "The card's gnn_uncertainty_min floor cannot be used, because the GNN gives "
        "no uncertainty."
    ),
    input_schema={"card": "SearchProgramCard", "universe": "list[CandidateRecord]"},
    output_schema={"candidates": "list[CandidateRecord]"},
)
RESOLVE_COUNT_TOOLSPEC = ToolSpec(
    name="resolve_count",
    description=(
        "SIZE a SearchProgramCard against the candidate universe -> ONLY the integer "
        "count of matching candidates ({\"n_matched\": <int>}). Takes the SAME card "
        "`resolve` takes and runs the SAME deterministic structural substructure + label "
        "filter, but returns NO candidate records / SMILES / property values — counts only, "
        "so a blind agent can check whether a motif narrows the universe to a workable size "
        "WITHOUT pulling the record payload over the wire. Unlike `resolve`, the count is "
        "NEVER capped: a motif matching more than the wire record-limit reports its TRUE "
        "count (so 'too broad' is visible). READ-ONLY: no freeze, no submit, no state change."
    ),
    input_schema={"card": "SearchProgramCard", "universe": "list[CandidateRecord]"},
    output_schema={"n_matched": "int"},
)
GENERATE_TOOLSPEC = ToolSpec(
    name="generate",
    description=(
        "Generate novel polymer SMILES PROPOSALS (not claims) via the injected "
        "generator (this repository includes none, see generate_available in server_info); RDKit-validated and "
        "novelty-gated against the PROVIDED exclude set — NOT verified against the "
        "full PI1M file."
    ),
    input_schema={"n": "int", "seed": "int", "exclude": "list[str]"},
    output_schema={"records": "list[GeneratedRecord]", "stats": "dict"},
)
CANDIDATE_ELIGIBILITY_TOOLSPEC = ToolSpec(
    name="candidate_eligibility",
    description=(
        "Source-agnostic ADMISSIBILITY gate over the SERVER-SEALED candidate universe "
        "— the set bound at server launch (the governance object the run/grant fixed), "
        "NOT caller-supplied records. CALL WITH AN EMPTY PAYLOAD {}: a `candidates` "
        "key (or any other key) is REFUSED, never silently ignored. "
        "Decides, per candidate, "
        "valid-record / canonical-identity / source-provenance / exactly-one-arena / "
        "not-in-frozen-TC_MD-training-set / canonical-dedup -> an accept/reject "
        "decision with a deterministic reason. ADMISSIBILITY ONLY: it does NOT score, "
        "rank, estimate uncertainty, predict constructibility, or judge 'promising'. "
        "The report_hash "
        "is the frozen universe manifest sealed into each arm's freeze."
    ),
    input_schema={
        "universe": "list[CandidateRecord]",
        "arena_assignment": "Mapping[str, set[Arena]]",
        "training_set": "TrainingSet",
    },
    output_schema={"report": "CandidateEligibilityReport"},
)
GNN_SCREEN_TOOLSPEC = ToolSpec(
    name="gnn_screen",
    description=(
        "Rank candidates by the GNN surrogate's PREDICTED claim property (MD "
        "fidelity, by NAME) and take the top-k -> CandidateRecords. Provide EITHER "
        "`candidates` (a list to rank) OR `card` (a SearchProgramCard): with a `card`, "
        "the SERVER resolves it over the server universe and ranks the matches, "
        "returning ONLY the top-k — so you can screen a large structural family WITHOUT "
        "materializing the full match set over the wire (use this instead of resolve+"
        "gnn_screen at full-universe scale). Set `apply_constraints=true` to ALSO screen "
        "by the claim_spec's secondary constraint windows (Tg / density) using the GNN's "
        "multi-property predictions BEFORE ranking, so the top-k already respects the full "
        "claim (maximize the primary property SUBJECT TO the windows) in ONE governed call. "
        "A screen whose required prediction signal is unavailable FAILS rather than "
        "fabricating a ranking."
    ),
    input_schema={
        "claim_spec": "ClaimSpec",
        "k": "int",
        "candidates": "list[CandidateRecord] (optional) — rank THIS list; provide this OR card",
        "card": (
            "SearchProgramCard (optional) — the server resolves it over the universe and ranks "
            "the matches, returning only the top-k; provide this OR candidates"
        ),
        "apply_constraints": (
            "bool (optional, default false) — also screen by the claim_spec's Tg / density "
            "constraint windows (GNN-predicted) before ranking; requires the surrogate to "
            "predict each constraint property"
        ),
    },
    output_schema={"candidates": "list[CandidateRecord]"},
)
ADEPT_ORACLE_TOOLSPEC = ToolSpec(
    name="adept_oracle_run",
    description=(
        "Submit one candidate to the ADEPT MD oracle and poll to terminal -> "
        "StageArtifacts (the verifier's evidence)."
    ),
    input_schema={"candidate": "CandidateRecord", "claim_spec": "ClaimSpec"},
    output_schema={"stage_artifacts": "list[StageArtifact]"},
)
# Certify a finished round
CERTIFY_ROUND_TOOLSPEC = ToolSpec(
    name="certify_round",
    description=(
        "Certify a FROZEN round's retained verifier evidence into a BLIND AGGREGATE "
        "verdict for the autonomous verified-ideation loop. Input: the round's "
        "frozen_content_hash (the seal the agent already holds). Output: ONLY "
        "{seal_hash, n_candidates, status_counts{hit/boundary/md_negative/...}, "
        "n_infra_failure, certified} — the SCIENTIFIC status histogram (INFRA_FAILURE "
        "segregated) over the SERVER's own retained (candidate, artifacts) evidence for "
        "that seal. It NEVER returns a per-candidate κ/property value or a per-candidate "
        "id/status. This is NOT the certifier (the deterministic "
        "adjudicator is never an MCP tool); it is its blind aggregate wrapper. Refuses a "
        "seal with no recorded oracle run."
    ),
    input_schema={"frozen_content_hash": "str"},
    output_schema={
        "seal_hash": "str",
        "n_candidates": "int",
        "status_counts": "dict[str, int]",
        "n_infra_failure": "int",
        "certified": "bool",
        # Target of the round
        "rung_index": "int",
        "rung_claim_spec_hash": "str",
        "ladder_hash": "str",
        "n_rungs": "int",
    },
)
# Show the category of each candidate after the round is certified
UNSEAL_ROUND_TOOLSPEC = ToolSpec(
    name="unseal_round",
    description=(
        "Reveal the per-candidate CATEGORICAL outcomes of an ALREADY-CERTIFIED round "
        "(post-certification unseal, pre-registered adaptive mode). Input: the round's "
        "frozen_content_hash. Output: {seal_hash, rung_index, n_rungs, n_candidates, "
        "outcomes{candidate_hash -> {status, highest_rung_hit}}} where status is the "
        "CertificateStatus literal at the round's BOUND rung (hit / boundary / "
        "hit_out_of_window / md_negative / verifier_envelope_failure / no_claim / "
        "promising / not_eligible / infra_failure) and highest_rung_hit is the HIGHEST grant-sealed "
        "ladder rung this candidate's evidence cleanly HITs (-1 = none). NEVER a raw "
        "κ/property value (allow-listed literals + rung indices only). Only hit / "
        "hit_out_of_window / boundary / md_negative are MD results. no_claim (value too "
        "noisy), verifier_envelope_failure (polymer could not be built), promising, "
        "not_eligible and infra_failure (calculation not finished) carry ZERO property "
        "information — never read them as a scientific negative. "
        "Refuses an unknown seal (no_round_for_seal) and a round not yet certified "
        "(round_not_certified — call certify_round first): per-round blindness holds "
        "until the verdict is sealed."
    ),
    input_schema={"frozen_content_hash": "str"},
    output_schema={
        "seal_hash": "str",
        "rung_index": "int",
        "n_rungs": "int",
        "n_candidates": "int",
        "outcomes": "dict[str, {status: str, highest_rung_hit: int}]",
    },
)
# Selection by a human expert
EXPERT_SELECT_TOOLSPEC = ToolSpec(
    name="expert_select",
    description=(
        "Replay a frozen, blind, pre-committed human-chemist selection "
        "(ExpertSelectionCard) over the eligible universe — a SEPARATE "
        "human-baseline track, NOT a primary arm. NO surrogate / NO uncertainty / "
        "NO MD at tournament time."
    ),
    input_schema={
        "card": "ExpertSelectionCard",
        "universe": "list[CandidateRecord]",
        "k": "int",
    },
    output_schema={"candidates": "list[CandidateRecord]"},
)

_DEFAULT_TOOLSPECS = (
    RESOLVE_TOOLSPEC,
    RESOLVE_COUNT_TOOLSPEC,
    GENERATE_TOOLSPEC,
    CANDIDATE_ELIGIBILITY_TOOLSPEC,
    GNN_SCREEN_TOOLSPEC,
    ADEPT_ORACLE_TOOLSPEC,
)


def build_default_registry() -> ToolRegistry:
    """A registry with all tools."""
    registry = ToolRegistry()
    for spec in _DEFAULT_TOOLSPECS:
        registry.register(spec)
    return registry
