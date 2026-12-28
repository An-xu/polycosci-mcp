"""MCP server that exposes the PolyCoSci tools and checks every call."""

from __future__ import annotations

import json
import logging
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from pydantic import ValidationError as PydanticValidationError

from .arms import GNNGreedyArm, _prediction_keys, screen_by_constraints, SurrogateKeyMismatch
from .adept_primitives import (
    _SUBMISSION_FAILURE_MESSAGES,
    AdeptCapabilities,
    AdeptExecutor,
    AdeptLogs,
    AdeptMeasurementBatch,
    AdeptMeasurementRequest,
    AdeptMeasurementResults,
    AdeptMeasurementStatus,
    AdeptSubmissionAuthorizer,
    AdeptSubmissionRefunder,
    AdeptSubmissionRefused,
    AdeptSubmissionReserver,
    adept_capabilities,
    candidate_canonical_key,
    collect_measurement_results,
    measurement_logs,
    measurement_status,
    resolve_property_requests,
    submit_measurement_batch,
)
from .adept_lane_ledger import AdeptLaneLedger
from .contracts import (
    CandidateRecord,
    CardProvenance,
    CertificateStatus,
    ClaimLadder,
    ClaimSpec,
    ExecutionProvenanceRecord,
    SearchProgramCard,
    SelectionCriterion,
    StageArtifact,
    StageName,
    StageStatus,
)
from .eligibility import CandidateEligibilityReport, candidate_eligibility
from .generation import GeneratorClient, generate
from .ledger import (
    FrozenArmRecord,
    canonical_hash,
    claim_spec_canonical_hash,
    ladder_canonical_hash,
)
from .mcp_session_log import (
    ToolCallSink,
    event_from_record,
    safe_freeze_seal,
    safe_provenance_hash,
    safe_tool_name,
)
from .admission import (
    AdmissionVerdict,
    admission_refusals,
    check_admission,
    check_apg_admission,
)
from .resolver import StructureMatcher, Surrogate, TrainingSet, TypingDryRun, resolve
from .round_certify import (
    DEFAULT_REL_STD_MAX,
    RoundVerdict,
    active_rung,
    candidate_statuses,
    certify_frozen_batch,
    highest_certified_rung,
    ladder_complete,
    synth_infra_stage,
)
from .task_spec import OutputRequest, TaskKind, TaskSpec
from .tools import (
    ADEPT_ORACLE_TOOLSPEC,
    CANDIDATE_ELIGIBILITY_TOOLSPEC,
    CERTIFY_ROUND_TOOLSPEC,
    GENERATE_TOOLSPEC,
    GNN_SCREEN_TOOLSPEC,
    RESOLVE_COUNT_TOOLSPEC,
    RESOLVE_TOOLSPEC,
    UNSEAL_ROUND_TOOLSPEC,
    ToolCallRecord,
    ToolCallResult,
    ToolCallStatus,
    ToolSpec,
    _is_reserved_name,
    record_tool_call,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GovernanceMCPError",
    "GovernanceTool",
    "GovernanceMCPServer",
    "OracleRunRequest",
    "OracleRunResult",
    "OracleSubmitResult",
    "OracleCollectResult",
    "FREEZE_TOOLSPEC",
    "MCP_ADEPT_ORACLE_TOOLSPEC",
    "ADEPT_ORACLE_COLLECT_TOOLSPEC",
    "ADEPT_CAPABILITIES_TOOLSPEC",
    "ADEPT_SUBMIT_TOOLSPEC",
    "ADEPT_STATUS_TOOLSPEC",
    "ADEPT_COLLECT_TOOLSPEC",
    "ADEPT_LOGS_TOOLSPEC",
    "CERTIFY_ROUND_TOOLSPEC",
    "PLAN_TASK_TOOLSPEC",
    "build_governance_mcp",
    "mcp_tool_result",
    "serve_stdio",
]


class GovernanceMCPError(Exception):
    """A tool call broke one of the server's rules."""


class UnavailableInThisMode(GovernanceMCPError):
    """The tool is not available in this server mode."""


class FreezeAdmissionRefusal(GovernanceMCPError):
    """``freeze`` refused the batch because a candidate cannot be built."""

    def __init__(self, message: str, *, offender_hashes: list[str]) -> None:
        super().__init__(message)
        self.offender_hashes = list(offender_hashes)


class EligibilityReportUnknownRefusal(GovernanceMCPError):
    """``freeze`` received an ``eligibility_report_hash`` that this server did not issue."""

    def __init__(self, message: str, *, report_hash: str) -> None:
        super().__init__(message)
        self.report_hash = report_hash


class PropertyNotScreenable(GovernanceMCPError):
    """The GNN cannot predict the requested property."""

    def __init__(self, message: str, *, screenable: list[str]) -> None:
        super().__init__(message)
        self.screenable = list(screenable)


class ResultsNotReadyRefusal(GovernanceMCPError):
    """``certify_round`` was called while some candidates are still running."""

    def __init__(self, message: str, *, n_pending: int, n_total: int) -> None:
        super().__init__(message)
        self.n_pending = int(n_pending)
        self.n_total = int(n_total)


class UnknownSealRefusal(GovernanceMCPError):
    """The given seal has no submitted round on this server."""


class RoundNotCertifiedRefusal(GovernanceMCPError):
    """``unseal_round`` was called before the round was certified."""


class UnknownBatchRefusal(GovernanceMCPError):
    """The given ``batch_id`` has no measurement batch on this server."""


class ServerNotReady(GovernanceMCPError):
    """The server is still installing packages or loading the library, or this failed."""


_RATIONALE_MAX_CHARS = 2000

FREEZE_TOOLSPEC = ToolSpec(
    name="freeze",
    description=(
        "Seal an arm's program + resolved candidate set into a tamper-evident "
        "FrozenArmRecord BEFORE any MD (the pre-MD commitment). The resulting "
        "frozen_content_hash is what adept_oracle_run requires — candidates must "
        "be frozen here before they can be submitted to the oracle, which "
        "structurally blocks post-hoc selection. INPUTS: arm_name (any label, e.g. "
        "'auto'); search_program_card (the selection recipe — pass {} if you selected "
        "via candidate_eligibility); candidate_records (FORWARD exactly the candidate "
        "objects candidate_eligibility returned for your arena). Optional: "
        "eligibility_report_hash + arena_label, also from candidate_eligibility's "
        "output; candidate_rationales ({candidate_hash: why you picked it} — free-text "
        "reasoning RECORDED + hash-sealed pre-MD, not used for certification; keys must be "
        "hashes of THIS batch, values <= 2000 chars)."
    ),
    input_schema={
        "arm_name": "str",
        "search_program_card": "SearchProgramCard",
        "candidate_records": "list[CandidateRecord]",
        "llm_model": "str",
        "prompt_hash": "str",
        "eligibility_report_hash": "str",
        "arena_label": "str",
        "candidate_rationales": "dict[str, str]",
    },
    output_schema={
        "arm_name": "str",
        "program_hash": "str (sha256)",
        "candidate_hashes": "list[str]",
        "llm_model": "str",
        "prompt_hash": "str (sha256 or empty)",
        "eligibility_report_hash": "str (sha256 or empty)",
        "arena_label": "str",
        "rationales_hash": "str (sha256 or empty)",
        "frozen_content_hash": "str (the sha256 seal)",
    },
)

MCP_ADEPT_ORACLE_TOOLSPEC = ToolSpec(
    name="adept_oracle_run",
    description=(
        "SUBMIT a PRE-FROZEN candidate set to the ADEPT MD oracle (NON-BLOCKING) and return "
        "IMMEDIATELY. INPUTS: frozen_arm (FORWARD the FrozenArmRecord that freeze returned, "
        "verbatim); candidate_records (the SAME list you passed to freeze); claim_spec (OPTIONAL — "
        "the objective is fixed server-side; omit it and the server uses its own). REFUSES a raw "
        "candidate list, a tampered or unfrozen set, or any seal the freeze tool did not issue "
        "(structurally blocks post-hoc selection). It pre-submits ALL candidates in PARALLEL and "
        "returns {frozen_content_hash, n_submitted, n_failed, status} WITHOUT polling — it does "
        "NOT block. THEN loop adept_oracle_collect {frozen_content_hash} (re-call until n_pending==0) "
        "to drain results, and finally certify_round {frozen_content_hash}. Returns NO κ."
    ),
    input_schema={
        "frozen_arm": "FrozenArmRecord",
        "candidate_records": "list[CandidateRecord]",
        "claim_spec": "ClaimSpec",
    },
    output_schema={
        "frozen_content_hash": "str",
        "n_submitted": "int",
        "n_failed": "int",
        "status": "str",
    },
)

ADEPT_ORACLE_COLLECT_TOOLSPEC = ToolSpec(
    name="adept_oracle_collect",
    description=(
        "DRAIN one non-blocking pass over a submitted oracle round: poll each still-pending "
        "candidate ONCE (no waiting) and record the results of any that finished. INPUT: "
        "{frozen_content_hash} (the seal adept_oracle_run returned). OUTPUT (COUNTS ONLY, never a "
        "κ/property value): {frozen_content_hash, n_total, n_done, n_pending, n_failed}. IDEMPOTENT "
        "— safe to re-call; each call drains more. The human/agent WAITS between calls (MD can "
        "take hours) and re-calls until n_pending==0; only then is the round ready for certify_round. "
        "REFUSES a seal with no submitted round (run adept_oracle_run first)."
    ),
    input_schema={"frozen_content_hash": "str"},
    output_schema={
        "frozen_content_hash": "str",
        "n_total": "int",
        "n_done": "int",
        "n_pending": "int",
        "n_failed": "int",
    },
)

ADEPT_CAPABILITIES_TOOLSPEC = ToolSpec(
    name="adept_capabilities",
    description=(
        "Discover raw ADEPT measurement capabilities. OUTPUT: supported properties, "
        "their explicit execution method (MD or DFT), ADEPT toggle, result file, and "
        "per-property runtime availability. This is read-only planning metadata; it is "
        "not a ClaimSpec and not a certificate."
    ),
    input_schema={},
    output_schema={"capabilities": "AdeptCapabilities"},
)

ADEPT_SUBMIT_TOOLSPEC = ToolSpec(
    name="adept_submit",
    description=(
        "Submit one or more candidates for raw ADEPT property measurement. INPUTS: "
        "candidate_records and property_requests [{property, method:auto|md|dft}], "
        "plus optional execution_options {charge_method, max_submissions}. This tool "
        "does NOT accept ClaimSpec and does NOT certify; it returns batch/job refs "
        "for later status/collect/log calls."
    ),
    input_schema={
        "candidate_records": "list[CandidateRecord]",
        "property_requests": "list[AdeptPropertyRequest]",
        "execution_options": "AdeptExecutionOptions",
    },
    output_schema={
        "batch_id": "str",
        "batch_status": "str (submitted|partial_failure|failed)",
        "jobs": "list[AdeptMeasurementJob]",
        "n_submitted": "int",
        "submission_failures": "list[AdeptSubmissionFailure]",
        "n_submission_failed": "int",
        "n_unattempted": "int",
        "partial_failure": "bool",
        "stage_toggles": "dict[str,int] — COMPLETE DO_* stage set, explicit 0/1",
        "is_certificate": "false (raw measurements are never certified)",
        "lane_ledger_status": "str",
        "note": "str",
    },
)

ADEPT_STATUS_TOOLSPEC = ToolSpec(
    name="adept_status",
    description=(
        "Poll status for a previously submitted raw ADEPT measurement batch. INPUT: "
        "{batch_id}. OUTPUT: per-job queued/running/completed/failed status. "
        "This is measurement job state, not certification."
    ),
    input_schema={"batch_id": "str"},
    output_schema={"status": "AdeptMeasurementStatus"},
)

ADEPT_COLLECT_TOOLSPEC = ToolSpec(
    name="adept_collect",
    description=(
        "Collect raw measured ADEPT property values for a submitted batch. INPUT: "
        "{batch_id}. OUTPUT: measured property values plus job/evidence provenance. "
        "These values are not certificates; use the governed certification layer "
        "separately with a finalized ClaimSpec."
    ),
    input_schema={"batch_id": "str"},
    output_schema={"results": "AdeptMeasurementResults"},
)

ADEPT_LOGS_TOOLSPEC = ToolSpec(
    name="adept_logs",
    description=(
        "Check bounded operational ADEPT log availability for a measurement batch. "
        "INPUT: {batch_id, optional job_id}. OUTPUT: availability diagnostics only; "
        "the raw log text is not returned. This is not certification."
    ),
    input_schema={"batch_id": "str", "job_id": "str"},
    output_schema={"logs": "AdeptLogs"},
)

PLAN_TASK_TOOLSPEC = ToolSpec(
    name="plan_task",
    description=(
        "VALIDATE a user/session TaskSpec (the INTENT layer above ClaimSpec) and get "
        "back a LEAK-FREE PLAN — which governed tools to call, in what order, for this "
        "task_kind. INPUTS (a TaskSpec): task_id; task_kind (discover / screen / "
        "verify_candidates / generate_candidates); candidate_sources (pi1m / generated / "
        "uploaded); optional claim_spec (the objective a certifying task certifies "
        "against — omit for screen / generate_candidates); budget (max_candidates / "
        "max_oracle_submissions / allow_crc — a REQUEST, never an authorization); "
        "output_requests (ranked_candidates / verifier_evidence / certificates — asking "
        "for 'certificates' with no claim_spec is REFUSED); optional natural_language_goal "
        "(intent for the search ONLY — it is NEVER echoed back, NEVER reaches the "
        "certifier). OUTPUT: {task_kind, certifies, recommended_tools, claim_spec_hash, "
        "budget} — it PLANS the run; it does NOT execute or orchestrate it (you still call "
        "the action tools yourself)."
    ),
    input_schema={
        "task_id": "str",
        "task_kind": "TaskKind",
        "candidate_sources": "list[CandidateSource]",
        "claim_spec": "ClaimSpec",
        "budget": "TaskBudget",
        "output_requests": "list[OutputRequest]",
        "natural_language_goal": "str",
    },
    output_schema={
        "task_kind": "str",
        "certifies": "bool",
        "recommended_tools": "list[str]",
        "claim_spec_hash": "str",
        "budget": "dict",
    },
)

SERVER_INFO_TOOLSPEC = ToolSpec(
    name="server_info",
    description=(
        "Self-identify this governed MCP server so you can CONFIRM you are driving the REAL "
        "gated server and not the synthetic DEMO — call it FIRST, before any freeze or MD. "
        "Takes NO input ({}). OUTPUT: {mode ('real' | 'demo' | 'search' | 'raw'); oracle (the oracle "
        "class name); synthetic_oracle (true ONLY for the demo StubOracle); universe_size (count of "
        "loaded candidates); gnn_screen_available; generate_available; claim_spec_hash (the sha256 of "
        "the claim_spec THIS server actually loaded, or '' when none is fixed); budget_used / "
        "budget_remaining (counts of REAL MD jobs already consumed / still authorized under the signed "
        "grant — the AUTHORITATIVE persistent count, accurate ACROSS sessions/restarts; both 0 when no "
        "grant gate)}. Every field is a count / bool / class-name / hash DERIVED from the server's "
        "wiring — it carries NO per-candidate value (κ/Tg/density). mode='demo' + synthetic_oracle=true "
        "means the in-memory synthetic demo (no real MD, tiny universe); mode='real' means a grant-gated "
        "ADEPT oracle over the real universe (universe_size in the ~10^5–10^6 range, "
        "gnn_screen_available=true). VERIFY claim_spec_hash EQUALS your run's expected hash before any "
        "freeze/MD — a mismatch means the server loaded a DIFFERENT claim_spec (e.g. a stale session); "
        "STOP if it differs. SIZE each round to budget_remaining — it is authoritative across sessions, "
        "unlike a collect probe (a fresh server does not know the rounds that a PRIOR session submitted). "
        "LADDER RUNS (governed target escalation): ladder_hash is the STABLE sha256 of the sealed "
        "ClaimLadder ('' = no ladder); active_rung_index / n_rungs locate the current rung; "
        "rung_claim_spec_hashes lists every rung's claim_spec hash in order. On a ladder server "
        "claim_spec_hash is the ACTIVE rung's hash and MOVES as rungs advance — gate on ladder_hash "
        "and verify claim_spec_hash == rung_claim_spec_hashes[active_rung_index]. "
        "LADDER COMPLETION: highest_certified_rung is the highest rung any certified verdict EARNED "
        "(-1 = none) and ladder_complete is true once the FINAL rung is earned. active_rung_index "
        "parks on the final rung, so it CANNOT tell 'top rung still open' from 'top rung earned' — "
        "read ladder_complete, not the index. When ladder_complete is true the ladder is DONE: do "
        "not submit another round unless the user explicitly asks for extra top-rung evidence."
    ),
    input_schema={},
    output_schema={
        "mode": "str",
        "oracle": "str",
        "synthetic_oracle": "bool",
        "universe_size": "int",
        "gnn_screen_available": "bool",
        "generate_available": "bool",
        "claim_spec_hash": "str",
        "budget_used": "int",
        "budget_remaining": "int",
        "ladder_hash": "str",
        "active_rung_index": "int",
        "n_rungs": "int",
        "rung_claim_spec_hashes": "list[str]",
        "highest_certified_rung": "int",
        "ladder_complete": "bool",
    },
)


@runtime_checkable
class Oracle(Protocol):
    """Runs ADEPT for one candidate."""

    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]: ...


class OracleRunRequest(BaseModel):
    """Input of ``adept_oracle_run``."""

    model_config = ConfigDict(frozen=True)

    frozen_arm: FrozenArmRecord
    candidate_records: list[CandidateRecord]
    claim_spec: ClaimSpec


@dataclass(frozen=True)
class OracleRunResult:
    """Result of ``adept_oracle_run``."""

    stage_artifacts: dict[str, list[StageArtifact]]
    tool_calls: list[ToolCallRecord]


@dataclass(frozen=True)
class OracleSubmitResult:
    """Result of a submit-only ``adept_oracle_run``."""

    frozen_content_hash: str
    n_submitted: int
    tool_calls: list[ToolCallRecord]
    # Jobs that could not be queued
    n_failed: int = 0


@dataclass(frozen=True)
class OracleCollectResult:
    """Result of ``adept_oracle_collect``: one pass over a pending round."""

    frozen_content_hash: str
    n_total: int
    n_done: int
    n_pending: int
    n_failed: int
    tool_calls: list[ToolCallRecord]


_PROVENANCE_RESULT_TYPES: tuple[type, ...] = (
    ToolCallResult,
    OracleRunResult,
    OracleSubmitResult,
    OracleCollectResult,
)


@dataclass(frozen=True)
class _RoundEvidence:
    """The server's record of one sealed round."""

    claim_spec: ClaimSpec
    authorized: list[CandidateRecord]
    collected: dict[str, list[StageArtifact]]
    exec_provs: dict[str, ExecutionProvenanceRecord] = field(default_factory=dict)
    # Target this round was submitted for
    rung_index: int = 0

    @property
    def n_total(self) -> int:
        return len(self.authorized)

    @property
    def pending_hashes(self) -> list[str]:
        """Candidates without a final result yet."""
        return [c.candidate_hash for c in self.authorized if c.candidate_hash not in self.collected]

    @property
    def is_complete(self) -> bool:
        """True when every candidate has a final result."""
        return not self.pending_hashes

    @property
    def members(self) -> list[tuple[CandidateRecord, list[StageArtifact]]]:
        """The ``(record, [StageArtifact])`` pairs of the whole round."""
        return [
            (rec, self.collected.get(rec.candidate_hash) or [synth_infra_stage(rec)])
            for rec in self.authorized
        ]


class _LadderState:
    """The targets and the history of certified rounds."""

    def __init__(self, ladder: ClaimLadder) -> None:
        self.ladder = ladder
        self.history: list[tuple[str, int, bool]] = []
        self._seals: set[str] = set()

    @property
    def n_rungs(self) -> int:
        return len(self.ladder.rungs)

    @property
    def active_rung(self) -> int:
        return active_rung(self.ladder, [(r, c) for _s, r, c in self.history])

    @property
    def highest_certified_rung(self) -> int:
        """Highest target reached so far (-1 = none)."""
        return highest_certified_rung(
            self.ladder, [(r, c) for _s, r, c in self.history]
        )

    @property
    def ladder_complete(self) -> bool:
        """True when the last target has been reached."""
        return ladder_complete(self.ladder, [(r, c) for _s, r, c in self.history])

    @property
    def active_spec(self) -> ClaimSpec:
        return self.ladder.rungs[self.active_rung]

    def record(self, seal: str, bound_rung: int, certified: bool) -> bool:
        """Add the outcome of one certified round; return False if it is already recorded."""
        key = str(seal)
        if key in self._seals:
            return False
        self.history.append((key, int(bound_rung), bool(certified)))
        self._seals.add(key)
        return True

    def has_seal(self, seal: str) -> bool:
        """True if this round already has a recorded outcome."""
        return str(seal) in self._seals

    def seed(self, entries: list[tuple[str, int, bool]]) -> None:
        """Load the saved history and check its range."""
        for seal, rung, certified in entries:
            if 0 <= int(rung) < self.n_rungs:
                self.record(seal, rung, certified)


@dataclass(frozen=True)
class UnsealRoundResult:
    """Result of ``unseal_round`` for one certified round."""

    seal: str
    rung_index: int
    n_rungs: int
    outcomes: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class GovernanceTool:
    """One MCP tool: its ``ToolSpec`` and its handler."""

    spec: ToolSpec
    handler: Callable[[Any], Any]


def _validated_oracle_run(
    oracle: Oracle, candidate: CandidateRecord, claim_spec: ClaimSpec
) -> list[StageArtifact]:
    """Run the oracle for one candidate and check that every returned stage belongs to it."""
    submitted_hash = candidate.candidate_hash
    result = oracle.run(candidate=candidate.model_copy(deep=True), claim_spec=claim_spec)
    if not isinstance(result, list) or not result:
        kind = type(result).__name__
        size = len(result) if isinstance(result, list) else "n/a"
        raise TypeError(
            f"oracle returned {kind} (len={size}); "
            "expected a non-empty list[StageArtifact]"
        )
    for idx, art in enumerate(result):
        if not isinstance(art, StageArtifact):
            raise TypeError(
                f"oracle output element {idx} is {type(art).__name__}, "
                "expected StageArtifact"
            )
        if art.candidate_hash != submitted_hash:
            raise ValueError(
                f"oracle output element {idx} carries candidate_hash "
                f"{art.candidate_hash!r}, which does not match the submitted "
                f"candidate_hash {submitted_hash!r} (mislabeled / "
                "fabricated artifact — not this candidate's evidence)"
            )
    return result


def _reseal_hash(frozen_arm: FrozenArmRecord, candidate_records: list[CandidateRecord]) -> str:
    """Compute ``frozen_content_hash`` again from the given candidates and the record's own fields.
    """
    return canonical_hash(
        _seal_from_record(frozen_arm, [c.candidate_hash for c in candidate_records])
    )


def _identity_hash(candidate: CandidateRecord) -> str:
    """Compute a candidate's hash from its own content."""
    return canonical_hash(
        {"source": candidate.source, "canonical": candidate.canonical_smiles}
    )


def _lane_key(candidate: CandidateRecord) -> str:
    """Candidate key that does not depend on its source."""

    return candidate_canonical_key(candidate)


def _raw_measurement_lane_keys(request: AdeptMeasurementRequest) -> set[str]:
    """Check raw measurement candidates and return their unique keys."""

    seen: set[str] = set()
    for candidate in request.candidate_records:
        if not candidate.canonical_smiles.strip():
            raise ValueError(
                f"candidate {candidate.candidate_hash!r} has blank canonical_smiles"
            )
        if _identity_hash(candidate) != candidate.candidate_hash:
            raise ValueError(
                f"candidate {candidate.candidate_hash!r} does not match its canonical identity"
            )
        seen.add(_lane_key(candidate))
    max_submissions = request.execution_options.max_submissions
    if max_submissions is not None and len(seen) > max_submissions:
        raise ValueError(
            f"measurement request has {len(seen)} unique candidates, "
            f"exceeding max_submissions={max_submissions}"
        )
    return seen


def _canonical_submission(candidate: CandidateRecord) -> CandidateRecord:
    """The record that is submitted to ADEPT, built from the canonical structure."""
    sealed_id = candidate.candidate_hash
    if (
        candidate.smiles == candidate.canonical_smiles
        and candidate.candidate_id == sealed_id
    ):
        return candidate
    return candidate.model_copy(
        update={"smiles": candidate.canonical_smiles, "candidate_id": sealed_id}
    )


def _canonical_for_scoring(candidate: CandidateRecord) -> CandidateRecord:
    """The record that the GNN scores, built from the canonical structure."""
    if candidate.smiles == candidate.canonical_smiles:
        return candidate
    return candidate.model_copy(update={"smiles": candidate.canonical_smiles})


def _verify_frozen_set(
    frozen_arm: FrozenArmRecord,
    candidate_records: list[CandidateRecord],
    issued_freezes: set[str],
) -> list[CandidateRecord]:
    """Check that a candidate set matches its seal before MD."""
    if not candidate_records:
        raise GovernanceMCPError(
            "adept_oracle_run refused: the frozen candidate set is EMPTY — there is "
            "nothing committed to submit. A real run must freeze a non-empty set first."
        )

    # No duplicates
    seen: set[str] = set()
    dups: list[str] = []
    for c in candidate_records:
        if c.candidate_hash in seen:
            dups.append(c.candidate_hash)
        seen.add(c.candidate_hash)
    if dups:
        raise GovernanceMCPError(
            "adept_oracle_run refused: duplicate candidate_hash in the submission "
            f"set {sorted(set(dups))} (would double-submit one polymer to MD). "
            "No submission."
        )

    # Every candidate has a canonical SMILES
    blank = [c.candidate_hash for c in candidate_records if not c.canonical_smiles.strip()]
    if blank:
        raise GovernanceMCPError(
            "adept_oracle_run refused: candidate(s) "
            f"{sorted(set(blank))} have an EMPTY/blank canonical_smiles (no canonical "
            "identity to verify — NO_CANONICAL_IDENTITY). The tournament's "
            "eligibility gate rejects these before freeze; the oracle does too. "
            "No submission."
        )

    # Each hash matches the candidate's own content
    tampered = [
        c.candidate_hash
        for c in candidate_records
        if _identity_hash(c) != c.candidate_hash
    ]
    if tampered:
        raise GovernanceMCPError(
            "adept_oracle_run refused: candidate(s) "
            f"{sorted(set(tampered))} carry a candidate_hash that does NOT match a "
            "recompute from their own canonical content (content-tampered record — "
            "hash reused but payload swapped). No submission."
        )

    # The record's own hash is consistent
    self_hash = canonical_hash(
        _seal_from_record(frozen_arm, frozen_arm.candidate_hashes)
    )
    if self_hash != frozen_arm.frozen_content_hash:
        raise GovernanceMCPError(
            "adept_oracle_run refused: the FrozenArmRecord seal is INVALID — its "
            "frozen_content_hash does not match a re-derivation from its own sealed "
            "fields (forged / corrupted seal). No submission."
        )

    # The candidates reproduce the seal
    supplied_hash = _reseal_hash(frozen_arm, candidate_records)
    if supplied_hash != frozen_arm.frozen_content_hash:
        raise GovernanceMCPError(
            "adept_oracle_run refused: the supplied candidate set does NOT match the "
            "pre-frozen seal (re-derived frozen_content_hash mismatch). This blocks "
            "post-hoc selection — candidates must be frozen BEFORE MD. Refusing to "
            "submit a raw / unfrozen set."
        )

    # The seal was issued by this server
    if frozen_arm.frozen_content_hash not in issued_freezes:
        raise GovernanceMCPError(
            "adept_oracle_run refused: this frozen_content_hash was NOT issued by the "
            "freeze tool in this session — a seal made in any other way (even one "
            "that is internally consistent) cannot be submitted. Freeze the set "
            "through the freeze tool BEFORE MD; that commitment is the post-hoc-"
            "selection block. No submission."
        )
    # Submit the canonical structures in sorted order
    ordered = sorted(candidate_records, key=lambda c: c.candidate_hash)
    return [_canonical_submission(c) for c in ordered]


def _seal_from_record(
    frozen_arm: FrozenArmRecord, candidate_hashes: list[str]
) -> dict[str, object]:
    """The dict that is hashed to seal a record."""
    seal: dict[str, object] = {
        "arm_name": frozen_arm.arm_name,
        "program_hash": frozen_arm.program_hash,
        "candidate_hashes": sorted(candidate_hashes),
        "llm_model": frozen_arm.llm_model,
        "prompt_hash": frozen_arm.prompt_hash,
    }
    if frozen_arm.eligibility_report_hash:
        seal["eligibility_report_hash"] = frozen_arm.eligibility_report_hash
    if frozen_arm.arena_label:
        seal["arena_label"] = frozen_arm.arena_label
    if frozen_arm.rationales_hash:
        seal["rationales_hash"] = frozen_arm.rationales_hash
    return seal


def _decode_wire_arg(value: Any) -> Any:
    """Decode a nested argument that arrived as a JSON string."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError, RecursionError):
            return value
    return value


def _coerce(model_cls: type[BaseModel], value: Any) -> Any:
    """Turn a mapping or JSON string into a validated model."""
    if isinstance(value, model_cls):
        return value
    if isinstance(value, str):
        value = _decode_wire_arg(value)
    return model_cls.model_validate(value)


def _coerce_adept_measurement_request(payload: Any) -> AdeptMeasurementRequest:
    """Turn an ``adept_submit`` payload into a validated request."""

    if isinstance(payload, dict):
        payload = dict(payload)
        for key in ("candidate_records", "property_requests", "execution_options"):
            if key in payload:
                payload[key] = _decode_wire_arg(payload[key])
    request = _coerce(AdeptMeasurementRequest, payload)
    if not isinstance(request, AdeptMeasurementRequest):
        raise ValueError("adept_submit requires an AdeptMeasurementRequest payload")
    return request


def _coerce_bool(value: Any, *, default: bool) -> bool:
    """Turn an input value into a boolean."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"ambiguous integer boolean: {value!r}")
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "1", "yes", "y", "on"}:
            return True
        if token in {"false", "0", "no", "n", "off", ""}:
            return False
    raise ValueError(f"not a recognizable boolean: {type(value).__name__}")


def _require(dep: Any, *, tool: str, name: str) -> Any:
    """Return ``dep``, or refuse the call when it is not set."""
    if dep is None:
        raise UnavailableInThisMode(
            f"tool {tool!r} is not configured: inject {name} into build_governance_mcp"
        )
    return dep


# Placeholder structure
_CARD_EXAMPLE = (
    'Format: {"selection_criterion": {"substructure_smarts": ["<SMARTS>", ...], '
    '"exclude_labeled": true}, "provenance": {"llm_model": "<your model>", '
    '"prompt_hash": "", "output_hash": ""}}. A polymer must match every SMARTS in the list.'
)

# Input help of each tool
_TOOL_INPUT_SPECS: dict[str, dict[str, Any]] = {
    "resolve": {
        "required": [
            ("card", "object", "a SearchProgramCard (substructure SMARTS / descriptor "
             "thresholds) to replay over the server universe; {} matches nothing. "
             + _CARD_EXAMPLE),
        ],
        "optional": [],
    },
    "resolve_count": {
        "required": [
            ("card", "object", "a SearchProgramCard (substructure SMARTS / descriptor "
             "thresholds) to SIZE over the server universe; returns ONLY the integer match "
             "count (no records); {} matches nothing. " + _CARD_EXAMPLE),
        ],
        "optional": [],
    },
    "gnn_screen": {
        "required": [
            ("claim_spec", "object", "the claim spec naming the property to rank by, e.g. "
             '{"property": "kappa", "objective": "maximize", "threshold": 0.45, '
             '"boundary_band": 0.02, "unit": "W/m-K", "constraints": []}'),
            ("k", "int", "how many top candidates to keep"),
        ],
        "usage": (
            "Provide EXACTLY ONE of `candidates` (rank THIS list) or `card` (screen the "
            "server universe by SMARTS) — never both, never neither. The card path ranks "
            "up to 20000 matches SERVER-SIDE (only the top-k crosses the wire; a broad "
            "card is a LONG call — raise the client timeout); a card matching more than "
            "20000 candidates is refused: size it with resolve_count first and narrow "
            "substructure_smarts. claim_spec.property must be a known claim name: kappa/tc/"
            "thermal_conductivity, tg/glass_transition, density/rho, rg, cp, dc, ri, visc, "
            "bulk_modulus, shear_modulus, young_modulus, homo, lumo, bandgap. candidates "
            "must be the FULL candidate objects candidate_eligibility/resolve returned — "
            "bare SMILES strings are refused."
        ),
        "optional": [
            ("candidates", "list", "the candidate objects to rank — forward what "
             "candidate_eligibility / resolve returned. Provide EITHER this OR `card`."),
            ("card", "object", "a SearchProgramCard — screen the SERVER universe by this "
             "structural filter and return the top-k by predicted property, server-side. Use "
             "INSTEAD of `candidates` to avoid materializing a large match set over the wire "
             "(bounded: at most 20000 matches are ranked per call). " + _CARD_EXAMPLE),
            ("apply_constraints", "bool", "true to ALSO screen by the claim_spec's secondary "
             "constraint windows (Tg / density) using the GNN's multi-property predictions "
             "BEFORE ranking — so the top-k already respects the full claim. Default false "
             "(rank by the primary property only); requires the surrogate to predict each "
             "constraint property."),
        ],
    },
    "generate": {
        "required": [
            ("n", "int", "how many novel candidates to generate"),
            ("seed", "int", "RNG seed for reproducibility"),
        ],
        "optional": [
            ("exclude", "list", "SMILES strings to exclude (a LIST, not a bare string)"),
        ],
    },
    "freeze": {
        "required": [
            ("arm_name", "str", 'any label for this batch, e.g. "auto"'),
            ("search_program_card", "object", "the selection recipe; pass {} if you "
             "selected via candidate_eligibility"),
            ("candidate_records", "list", "FORWARD exactly the candidate objects "
             "candidate_eligibility returned for your arena"),
        ],
        "optional": [
            ("eligibility_report_hash", "str", "from candidate_eligibility's output"),
            ("arena_label", "str", 'from candidate_eligibility, e.g. "arena_a"'),
            ("llm_model", "str", "the model that selected this set; recorded in the "
             "seal's provenance"),
            ("prompt_hash", "str", 'MUST be "" or a 64-hex sha256 — any other text is '
             'normalized to "" before the seal, so pass "" unless you hold a real '
             "prompt hash (a mismatch would make adept_oracle_run refuse the seal)"),
            ("candidate_rationales", "object", "OPTIONAL {candidate_hash: why you "
             "picked it} — free-text reasoning, RECORDED + hash-sealed pre-MD, not "
             "used for certification. Every key MUST be a candidate_hash of THIS batch and "
             "every value a string of <= 2000 chars (else the freeze refuses)"),
        ],
    },
    "adept_oracle_run": {
        "required": [
            ("frozen_arm", "object", "FORWARD the FrozenArmRecord that freeze returned, verbatim"),
            ("candidate_records", "list", "the SAME candidate_records you passed to freeze"),
        ],
        "optional": [
            ("claim_spec", "object", "OPTIONAL — the discovery objective is FIXED server-side; "
             "omit it and the server uses its own (supplying a mismatching one is refused)"),
        ],
    },
    "adept_oracle_collect": {
        "required": [
            ("frozen_content_hash", "str", "the seal adept_oracle_run returned (the round "
             "you are draining); re-call until n_pending == 0"),
        ],
        "optional": [],
    },
    "adept_capabilities": {
        "required": [],
        "optional": [],
    },
    "adept_submit": {
        "required": [
            ("candidate_records", "list", "candidate records to measure; raw SMILES lists are not enough"),
            ("property_requests", "list", "requested properties with method auto / md / dft"),
        ],
        "optional": [
            ("execution_options", "object", "charge_method and max_submissions for this raw measurement batch"),
        ],
    },
    "adept_status": {
        "required": [
            ("batch_id", "str", "the batch_id returned by adept_submit"),
        ],
        "optional": [],
    },
    "adept_collect": {
        "required": [
            ("batch_id", "str", "the batch_id returned by adept_submit"),
        ],
        "optional": [],
    },
    "adept_logs": {
        "required": [
            ("batch_id", "str", "the batch_id returned by adept_submit"),
        ],
        "optional": [
            ("job_id", "str", "optional job_id returned by adept_submit to fetch one job's logs"),
        ],
    },
    "certify_round": {
        "required": [
            ("frozen_content_hash", "str", "the seal freeze returned (and that you ran "
             "adept_oracle_run on)"),
        ],
        "optional": [],
    },
    "unseal_round": {
        "required": [
            ("frozen_content_hash", "str", "the seal of an ALREADY-CERTIFIED round "
             "(certify_round must have sealed its verdict first)"),
        ],
        "optional": [],
    },
    "candidate_eligibility": {
        "required": [],
        "optional": [],
        "usage": (
            "candidate_eligibility takes an EMPTY payload {}: eligibility is evaluated "
            "over the SERVER-SEALED candidate universe bound at launch (the governance "
            "object the run/grant fixed), never over caller-supplied records — a "
            "`candidates` key is refused rather than silently ignored. Call with {} and "
            "forward the ADMITTED records it returns (verbatim) into freeze."
        ),
    },
    "plan_task": {
        "required": [
            ("task_id", "str", "any id for this task/session"),
            ("task_kind", "str", "discover / screen / verify_candidates / "
             "generate_candidates / measure_candidates"),
        ],
        "optional": [
            ("candidate_sources", "list", "pi1m / generated / uploaded"),
            ("claim_spec", "object", "the objective a certifying task certifies against; "
             "OMIT for screen / generate_candidates"),
            ("budget", "object", "max_candidates / max_oracle_submissions / allow_crc — "
             "a REQUEST, never an authorization"),
            ("output_requests", "list", "ranked_candidates / measured_properties / "
             "verifier_evidence / certificates ('certificates' REQUIRES a claim_spec)"),
            ("natural_language_goal", "str", "intent for the search ONLY — never echoed "
             "back, never reaches the certifier"),
        ],
    },
}


# Python type names to JSON Schema type names
_WIRE_TYPE_MAP: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "bool": "boolean",
    "float": "number",
    "list": "array",
    "object": "object",
}


def _input_schema_for(tool: str) -> dict[str, Any]:
    """JSON Schema of a tool's input, built from ``_TOOL_INPUT_SPECS``."""
    schema: dict[str, Any] = {"type": "object", "additionalProperties": True}
    spec = _TOOL_INPUT_SPECS.get(safe_tool_name(tool))
    if spec is None:
        return schema
    properties: dict[str, Any] = {}
    for key, type_hint, hint in list(spec["required"]) + list(spec.get("optional") or []):
        prop: dict[str, Any] = {"description": hint}
        wire_type = _WIRE_TYPE_MAP.get(type_hint)
        if wire_type:
            prop["type"] = wire_type
        properties[key] = prop
    if properties:
        schema["properties"] = properties
    required = [key for key, _, _ in spec["required"]]
    if required:
        schema["required"] = required
    usage = spec.get("usage")
    if usage:
        schema["description"] = usage
    return schema


def _input_guidance_for(tool: str, missing: list[str]) -> str:
    """Input help for a tool, built from ``_TOOL_INPUT_SPECS``."""
    tool = safe_tool_name(tool)
    spec = _TOOL_INPUT_SPECS.get(tool)
    if spec is None:
        return f"{tool}: invalid input payload."
    required = spec["required"]
    optional = spec.get("optional") or []
    usage = spec.get("usage")
    req_keys = {k for k, _, _ in required}
    miss = sorted(k for k in missing if k in req_keys)
    lines = [f"{tool} could not run: required input was missing or malformed."]
    if usage:
        lines.append(usage)
    if required:
        lines.append("Required keys:")
        lines += [f"  - {k} ({t}): {h}" for k, t, h in required]
    if optional:
        lines.append("Optional keys: " + ", ".join(f"{k} ({t}): {h}" for k, t, h in optional))
    if miss:
        lines.append(f"Missing required: {miss}")
    return "\n".join(lines)


class MCPToolInputError(GovernanceMCPError):
    """Invalid tool input: the tool and the missing keys."""

    def __init__(self, tool: str, missing: list[str]) -> None:
        self.tool = tool
        self.missing = list(missing)
        super().__init__(f"{tool}: missing/invalid input {sorted(self.missing)}")

    @property
    def agent_message(self) -> str:
        return _input_guidance_for(self.tool, self.missing)


def _require_payload_keys(payload: Any, *, tool: str) -> dict[str, Any]:
    """Check that ``payload`` is a dict with every required key."""
    required = _TOOL_INPUT_SPECS[tool]["required"]
    if not isinstance(payload, dict):
        raise MCPToolInputError(tool, [k for k, _, _ in required])
    missing = [k for k, _, _ in required if k not in payload]
    if missing:
        raise MCPToolInputError(tool, missing)
    return payload


_RERAISED_REFUSAL_TYPES: tuple[type[Exception], ...] = (
    MCPToolInputError,
    GovernanceMCPError,
    AdeptSubmissionRefused,
    PydanticValidationError,
)


def _record_tool_call_surfacing_refusals(
    *,
    spec: ToolSpec,
    inputs: Any,
    run: Callable[[], Any],
) -> ToolCallResult:
    """Like ``record_tool_call``, but raises refusals again after recording them."""
    holder: dict[str, Exception] = {}

    def _run() -> Any:
        try:
            return run()
        except _RERAISED_REFUSAL_TYPES as exc:
            holder["exc"] = exc
            raise

    result = record_tool_call(spec=spec, inputs=inputs, run=_run)
    if "exc" in holder:
        raise holder["exc"]
    return result


def _default_search_program_card(
    arm_name: str, selection_criterion: Any = None
) -> SearchProgramCard:
    """Default card for a batch that was chosen without a search card."""
    crit = (
        _coerce(SelectionCriterion, selection_criterion)
        if selection_criterion
        else SelectionCriterion()
    )
    return SearchProgramCard(
        arm_name=arm_name,
        selection_criterion=crit,
        provenance=CardProvenance(
            llm_model="direct_selection",
            prompt_hash=canonical_hash({"selection": "direct"}),
            output_hash=canonical_hash(crit.model_dump()),
        ),
    )


# ---------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------
def _make_resolve_handler(
    *,
    universe: list[CandidateRecord] | None,
    matcher: StructureMatcher | None,
    surrogate: Surrogate | None,
    training_set: TrainingSet | None,
    typing_preflight: TypingDryRun | None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``resolve`` handler, which returns the library polymers that match a card."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        _require_payload_keys(payload, tool="resolve")
        card = _coerce(SearchProgramCard, payload["card"])
        uni = _require(universe, tool="resolve", name="universe")
        match = _require(matcher, tool="resolve", name="matcher")
        ts = _require(training_set, tool="resolve", name="training_set")
        return record_tool_call(
            spec=RESOLVE_TOOLSPEC,
            inputs={"card": card, "universe": uni},
            run=lambda: resolve(
                card=card,
                universe=uni,
                matcher=match,
                surrogate=surrogate,
                training_set=ts,
                typing_preflight=typing_preflight,
            ),
        )

    return _handle


def _make_resolve_count_handler(
    *,
    universe: list[CandidateRecord] | None,
    matcher: StructureMatcher | None,
    surrogate: Surrogate | None,
    training_set: TrainingSet | None,
    typing_preflight: TypingDryRun | None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``resolve_count`` handler, which counts the library polymers that match a card."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        _require_payload_keys(payload, tool="resolve_count")
        card = _coerce(SearchProgramCard, payload["card"])
        uni = _require(universe, tool="resolve_count", name="universe")
        match = _require(matcher, tool="resolve_count", name="matcher")
        ts = _require(training_set, tool="resolve_count", name="training_set")
        return record_tool_call(
            spec=RESOLVE_COUNT_TOOLSPEC,
            inputs={"card": card, "universe": uni},
            run=lambda: len(
                resolve(
                    card=card,
                    universe=uni,
                    matcher=match,
                    surrogate=surrogate,
                    training_set=ts,
                    typing_preflight=typing_preflight,
                )
            ),
        )

    return _handle


def _make_eligibility_handler(
    *,
    universe: list[CandidateRecord] | None,
    arena_assignment: Any,
    training_set: TrainingSet | None,
    issued_reports: set[str] | None = None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``candidate_eligibility`` handler, which checks the whole library."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        if isinstance(payload, dict) and payload:
            raise MCPToolInputError("candidate_eligibility", [])
        uni = _require(universe, tool="candidate_eligibility", name="universe")
        arenas = _require(
            arena_assignment, tool="candidate_eligibility", name="arena_assignment"
        )
        ts = _require(training_set, tool="candidate_eligibility", name="training_set")
        def _run():
            report = candidate_eligibility(
                universe=uni, arena_assignment=arenas, training_set=ts
            )
            rh = getattr(report, "report_hash", "")
            if issued_reports is not None and isinstance(rh, str) and rh:
                issued_reports.add(rh)
            return report

        return record_tool_call(
            spec=CANDIDATE_ELIGIBILITY_TOOLSPEC,
            inputs={"universe": uni},
            run=_run,
        )

    return _handle


def _make_gnn_screen_handler(
    *,
    surrogate: Surrogate | None,
    training_set: TrainingSet | None,
    universe: list[CandidateRecord] | None = None,
    matcher: StructureMatcher | None = None,
    typing_preflight: TypingDryRun | None = None,
    server_claim_spec: ClaimSpec | None = None,
    ladder_state: "_LadderState | None" = None,
    expose_scores: bool = False,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``gnn_screen`` handler, which ranks candidates by the GNN prediction and returns
    the top k.
    """

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        surr = _require(surrogate, tool="gnn_screen", name="surrogate")
        _require_payload_keys(payload, tool="gnn_screen")
        claim_spec = _coerce(ClaimSpec, payload["claim_spec"])
        # On a server with a fixed objective, rank by that objective
        fixed_spec = (
            ladder_state.active_spec if ladder_state is not None else server_claim_spec
        )
        if fixed_spec is not None:
            if claim_spec.property != fixed_spec.property:
                raise GovernanceMCPError(
                    "gnn_screen refused: this server ranks ONLY by its fixed claim_spec property "
                    f"({fixed_spec.property!r}); a different ranking property "
                    f"({claim_spec.property!r}) is not allowed — pass the run's own objective."
                )
            claim_spec = fixed_spec
        # Refuse an unknown property
        from .oracle_adept import CLAIM_TO_TYPE as _CLAIM_TO_TYPE

        if str(claim_spec.property).lower() not in _CLAIM_TO_TYPE:
            raise MCPToolInputError("gnn_screen", ["claim_spec"])
        k = int(payload["k"])
        try:
            apply_constraints = _coerce_bool(
                payload.get("apply_constraints"), default=False
            )
        except ValueError as exc:
            raise MCPToolInputError("gnn_screen", ["apply_constraints"]) from exc
        has_card = payload.get("card") is not None
        has_candidates = payload.get("candidates") is not None
        if has_card and has_candidates:
            # Take candidates or a card, not both
            raise MCPToolInputError("gnn_screen", [])
        if has_card:
            # Rank the library polymers that match the card
            uni = _require(universe, tool="gnn_screen", name="universe")
            match = _require(matcher, tool="gnn_screen", name="matcher")
            ts = _require(training_set, tool="gnn_screen", name="training_set")
            card = _coerce(SearchProgramCard, payload["card"])
            try:
                candidates = resolve(
                    card=card,
                    universe=uni,
                    matcher=match,
                    surrogate=surr,
                    training_set=ts,
                    typing_preflight=typing_preflight,
                )
            except GovernanceMCPError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise GovernanceMCPError(
                    "gnn_screen: resolving the card over the server universe failed "
                    f"({type(exc).__name__}) — check the card's substructure_smarts."
                ) from exc
            # Refuse a card with too many matches
            if len(candidates) > _GNN_SCREEN_CARD_CAP:
                raise MCPToolInputError("gnn_screen", ["card"])
        elif has_candidates:
            raw_candidates = _decode_wire_arg(payload["candidates"])
            if not isinstance(raw_candidates, list):
                raise MCPToolInputError("gnn_screen", ["candidates"])
            candidates = [_coerce(CandidateRecord, c) for c in raw_candidates]
            if any(not isinstance(c, CandidateRecord) for c in candidates):
                raise MCPToolInputError("gnn_screen", ["candidates"])
        else:
            raise MCPToolInputError("gnn_screen", [])
        tampered = [
            c.candidate_hash for c in candidates if _identity_hash(c) != c.candidate_hash
        ]
        if tampered:
            raise GovernanceMCPError(
                "gnn_screen refused: candidate(s) "
                f"{sorted(set(tampered))} carry a candidate_hash that does NOT match a "
                "recompute from their own canonical content (content-tampered record — "
                "hash reused but canonical/source swapped). Not scored."
            )
        canonical_candidates = [_canonical_for_scoring(c) for c in candidates]
        arm = GNNGreedyArm()

        def _screen_and_rank() -> list[CandidateRecord]:
            # With apply_constraints, keep only candidates predicted to lie inside the windows of
            # the claim
            pool = canonical_candidates
            if apply_constraints:
                pool, _ = screen_by_constraints(
                    claim_spec=claim_spec, universe=pool, surrogate=surr
                )
            try:
                ranked = arm.select(
                    claim_spec=claim_spec,
                    universe=pool,
                    surrogate=surr,
                    training_set=training_set,
                    k=k,
                )
            except SurrogateKeyMismatch as exc:
                from .oracle_adept import CLAIM_TO_TYPE as _CTT

                raise PropertyNotScreenable(
                    str(exc),
                    screenable=[key for key in exc.available if key in _CTT],
                ) from exc
            if not expose_scores:
                return ranked
            # On a search server, also return the predicted values
            keys = _prediction_keys(claim_spec.property)
            predicted: dict[str, float | None] = {}
            for rec in ranked:
                prediction = surr.predict(rec.smiles)
                value = next((prediction[key] for key in keys if key in prediction), None)
                predicted[rec.candidate_hash] = None if value is None else float(value)
            return {"records": ranked, "predicted_by_hash": predicted}

        screen_inputs: dict[str, Any] = {
            "claim_property": claim_spec.property,
            "k": k,
            "candidate_hashes": [c.candidate_hash for c in canonical_candidates],
        }
        if apply_constraints:
            screen_inputs["apply_constraints"] = True
            screen_inputs["claim_spec_hash"] = claim_spec_canonical_hash(claim_spec)
        return _record_tool_call_surfacing_refusals(
            spec=GNN_SCREEN_TOOLSPEC,
            inputs=screen_inputs,
            run=_screen_and_rank,
        )

    return _handle


def _make_generate_handler(
    *, generator: GeneratorClient | None
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``generate`` handler, which proposes new SMILES with the RNN."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        gen = _require(generator, tool="generate", name="generator")
        _require_payload_keys(payload, tool="generate")
        raw_n, raw_seed = payload.get("n"), payload.get("seed")
        if isinstance(raw_n, bool) or not isinstance(raw_n, int):
            raise MCPToolInputError("generate", ["n"])
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise MCPToolInputError("generate", ["seed"])
        n, seed = raw_n, raw_seed
        if n < 0:
            raise MCPToolInputError("generate", ["n"])
        reseed = getattr(gen, "with_seed", None)
        if callable(reseed):
            gen = reseed(seed)
        exclude_raw = payload.get("exclude")
        if exclude_raw is None:
            exclude_canonical: list[str] = []
        elif isinstance(exclude_raw, str):
            raise GovernanceMCPError(
                "generate refused: 'exclude' must be a LIST of SMILES strings, not a "
                "bare string (a bare string is an iterable of characters, which would "
                "silently exclude single characters and diverge the provenance hash "
                "from the real novelty gate)."
            )
        else:
            exclude_canonical = sorted(str(s) for s in exclude_raw)
        return record_tool_call(
            spec=GENERATE_TOOLSPEC,
            inputs={"n": n, "seed": seed, "exclude": exclude_canonical},
            run=lambda: generate(
                n, seed=seed, exclude=exclude_canonical, generator_client=gen
            ),
        )

    return _handle


def _make_freeze_handler(
    issued_freezes: set[str],
    issued_eligibility_reports: set[str] | None = None,
    expected_report_hash: Callable[[], str] | None = None,
    raw_submitted_canonical_keys: set[str] | None = None,
    frozen_canonical_keys: set[str] | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    persist: Callable[[], None] = lambda: None,
    matcher: StructureMatcher | None = None,
    typing_preflight: TypingDryRun | None = None,
    certification_disabled: bool = False,
    card_dir: Path | None = None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``freeze`` handler, which seals a batch."""
    from .ledger import freeze_arm

    def _handle_freeze(payload: dict[str, Any]) -> ToolCallResult:
        # No sealing on a server without certification
        if certification_disabled:
            raise UnavailableInThisMode(
                "freeze refused: this server runs NO certification (search / raw-measure "
                "mode) — a frozen seal would lead nowhere. Use gnn_screen/generate (search) "
                "or the raw adept_* tools (raw), or a certifying real/demo server to freeze."
            )
        _require_payload_keys(payload, tool="freeze")
        arm_name = payload["arm_name"]
        # Read the card
        card_in = _decode_wire_arg(payload["search_program_card"])
        if isinstance(card_in, SearchProgramCard):
            card = card_in
        elif isinstance(card_in, dict) and card_in.get("provenance"):
            card = _coerce(SearchProgramCard, card_in)
        else:
            # Make a default card when none is given
            card = _default_search_program_card(
                arm_name,
                card_in.get("selection_criterion") if isinstance(card_in, dict) else None,
            )
        records_in = _decode_wire_arg(payload["candidate_records"])
        candidate_records = (
            [_coerce(CandidateRecord, c) for c in records_in]
            if isinstance(records_in, list)
            else records_in
        )
        if isinstance(candidate_records, list) and any(
            not isinstance(c, CandidateRecord) for c in candidate_records
        ):
            raise MCPToolInputError("freeze", ["candidate_records"])
        # Read the reason given for each candidate
        rationales_in = _decode_wire_arg(payload.get("candidate_rationales"))
        candidate_rationales: dict[str, str] | None = None
        if rationales_in not in (None, {}):
            if not isinstance(rationales_in, dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in rationales_in.items()
            ):
                raise MCPToolInputError("freeze", ["candidate_rationales"])
            if not isinstance(candidate_records, list):
                raise MCPToolInputError("freeze", ["candidate_records"])
            batch_hashes = {c.candidate_hash for c in candidate_records}
            if any(k not in batch_hashes for k in rationales_in) or any(
                len(v) > _RATIONALE_MAX_CHARS for v in rationales_in.values()
            ):
                raise MCPToolInputError("freeze", ["candidate_rationales"])
            candidate_rationales = dict(rationales_in)
        # Check that every candidate can be built
        if isinstance(candidate_records, list) and candidate_records:
            if matcher is None:
                raise GovernanceMCPError(
                    "freeze refused: this server has no injected StructureMatcher, so "
                    "the APG admission gate cannot run — declaring the check "
                    "unavailable (build the server with matcher=...) instead of "
                    "sealing an unscreened batch."
                )
            refused = admission_refusals(
                candidate_records, matcher=matcher, typing_preflight=typing_preflight
            )
            if refused:
                details = "; ".join(
                    f"{candidate.candidate_hash}: {verdict.reason}"
                    for candidate, verdict in refused
                )
                raise FreezeAdmissionRefusal(
                    f"freeze refused: {len(refused)} candidate(s) are not "
                    f"APG-admissible (the ADEPT/pysimm build would FATAL-crash) — "
                    f"{details}. Remove them and re-freeze.",
                    offender_hashes=[
                        candidate.candidate_hash for candidate, _ in refused
                    ],
                )
        if isinstance(candidate_records, list):
            lane_keys = {_lane_key(rec) for rec in candidate_records}
            if adept_lane_ledger is not None:
                # Reserve the candidates for certification
                if lane_keys and not adept_lane_ledger.reserve_frozen(lane_keys):
                    raise GovernanceMCPError(
                        "freeze refused: canonical polymer(s) were already raw ADEPT-submitted; "
                        "use the governed freeze -> "
                        "adept_oracle_run -> certify_round path for certifiable evidence."
                    )
            else:
                tainted = sorted(k for k in lane_keys if k in (raw_submitted_canonical_keys or set()))
                if tainted:
                    raise GovernanceMCPError(
                        "freeze refused: canonical polymer(s) were already raw ADEPT-submitted; "
                        "use the governed freeze -> "
                        "adept_oracle_run -> certify_round path for certifiable evidence."
                    )
        llm_model = payload.get("llm_model", "baseline")
        prompt_hash = safe_provenance_hash(payload.get("prompt_hash", ""))
        eligibility_report_hash = safe_provenance_hash(payload.get("eligibility_report_hash", ""))
        # Check the eligibility report hash
        if eligibility_report_hash and issued_eligibility_reports is not None:
            if (
                eligibility_report_hash not in issued_eligibility_reports
                and expected_report_hash is not None
            ):
                expected = expected_report_hash()
                if expected:
                    issued_eligibility_reports.add(expected)
            if (
                issued_eligibility_reports
                and eligibility_report_hash not in issued_eligibility_reports
            ):
                raise EligibilityReportUnknownRefusal(
                    "freeze refused: eligibility_report_hash was not issued by this "
                    "server's candidate_eligibility",
                    report_hash=eligibility_report_hash,
                )
        arena_label = _safe_arena_label(payload.get("arena_label", ""))
        freeze_inputs = {
            "arm_name": arm_name,
            "card": card,
            "candidate_records": candidate_records,
            "llm_model": llm_model,
            "prompt_hash": prompt_hash,
            "eligibility_report_hash": eligibility_report_hash,
            "arena_label": arena_label,
        }
        if candidate_rationales:
            freeze_inputs["candidate_rationales"] = candidate_rationales

        def _freeze_and_mark() -> FrozenArmRecord:
            return freeze_arm(
                arm_name=arm_name,
                search_program_card=card,
                candidate_records=candidate_records,
                llm_model=llm_model,
                prompt_hash=prompt_hash,
                eligibility_report_hash=eligibility_report_hash,
                arena_label=arena_label,
                candidate_rationales=candidate_rationales,
            )

        result = record_tool_call(
            spec=FREEZE_TOOLSPEC,
            inputs=freeze_inputs,
            run=_freeze_and_mark,
        )
        # Remember the seal
        if result.record.status is ToolCallStatus.OK and isinstance(
            result.output, FrozenArmRecord
        ):
            issued_freezes.add(result.output.frozen_content_hash)
            if frozen_canonical_keys is not None and isinstance(candidate_records, list):
                frozen_canonical_keys.update(_lane_key(rec) for rec in candidate_records)
            persist()
            # Save the card and the reasons
            if card_dir is not None:
                try:
                    card_dir.mkdir(parents=True, exist_ok=True)
                    seal16 = str(result.output.frozen_content_hash)[:16]
                    card_payload = {
                        "frozen_content_hash": result.output.frozen_content_hash,
                        "arm_name": result.output.arm_name,
                        "program_hash": result.output.program_hash,
                        "rationales_hash": result.output.rationales_hash,
                        "search_program_card": card.model_dump(),
                        "candidate_rationales": candidate_rationales or {},
                    }
                    (card_dir / f"frozen_card_{seal16}.json").write_text(
                        json.dumps(card_payload, indent=2, sort_keys=True, default=str),
                        encoding="utf-8",
                    )
                except Exception:  # noqa: BLE001
                    pass
        return result

    return _handle_freeze


def _make_oracle_handler(
    oracle: Oracle,
    issued_freezes: set[str],
    round_evidence: dict[str, _RoundEvidence],
    *,
    claim_spec: ClaimSpec | None = None,
    ladder_state: _LadderState | None = None,
    persist: Callable[[], None] = lambda: None,
    matcher: StructureMatcher | None = None,
    typing_preflight: TypingDryRun | None = None,
) -> Callable[[Any], OracleSubmitResult]:
    """Build the ``adept_oracle_run`` handler, which submits a sealed batch to MD."""

    def _handle_oracle(payload: Any) -> OracleSubmitResult:
        # No certification MD on this server
        if getattr(oracle, "DISABLES_CERTIFICATION", False):
            raise UnavailableInThisMode(
                "adept_oracle_run refused: this server runs NO verification MD "
                "(search / raw-measure mode) — use the search tools (gnn_screen / generate) or the "
                "raw adept_* measurement tools."
            )
        # The objective: the active target or the fixed claim_spec
        bound_rung = ladder_state.active_rung if ladder_state is not None else 0
        fixed_spec = (
            ladder_state.ladder.rungs[bound_rung] if ladder_state is not None else claim_spec
        )
        if not isinstance(payload, OracleRunRequest):
            # Decode nested arguments
            if isinstance(payload, dict):
                payload = {
                    k: (_decode_wire_arg(v) if k in ("frozen_arm", "candidate_records", "claim_spec") else v)
                    for k, v in payload.items()
                }
            if isinstance(payload, dict) and "claim_spec" not in payload and fixed_spec is not None:
                payload = {**payload, "claim_spec": fixed_spec.model_dump(mode="json")}
            _require_payload_keys(payload, tool="adept_oracle_run")
        request = _coerce(OracleRunRequest, payload)
        if not isinstance(request, OracleRunRequest):
            raise GovernanceMCPError(
                "adept_oracle_run requires an OracleRunRequest (a sealed "
                "FrozenArmRecord + its candidate_records), not a raw candidate list."
            )
        # The request must use the server's objective
        if fixed_spec is not None and claim_spec_canonical_hash(
            request.claim_spec
        ) != claim_spec_canonical_hash(fixed_spec):
            if ladder_state is not None:
                raise GovernanceMCPError(
                    "adept_oracle_run claim_spec does not match the ACTIVE rung of the "
                    f"server's claim ladder (active rung {bound_rung} of "
                    f"{ladder_state.n_rungs}) — refusing (the objective escalates "
                    "server-side per the sealed ladder; omit claim_spec or pass the "
                    "active rung's spec from server_info)."
                )
            raise GovernanceMCPError(
                "adept_oracle_run claim_spec does not match the server's fixed discovery "
                "objective — refusing (the claim_spec is fixed server-side, not "
                "agent-chosen)."
            )
        effective = fixed_spec if fixed_spec is not None else request.claim_spec
        # Check the seal
        authorized = _verify_frozen_set(
            request.frozen_arm, request.candidate_records, issued_freezes
        )

        # Check that every candidate can be built
        if authorized:
            if matcher is None:
                raise GovernanceMCPError(
                    "adept_oracle_run refused: this server has no injected "
                    "StructureMatcher, so the APG admission gate cannot re-check the "
                    "frozen set — declaring the check unavailable (build the server "
                    "with matcher=...) instead of submitting an unscreened batch."
                )
            _refused = admission_refusals(
                authorized, matcher=matcher, typing_preflight=typing_preflight
            )
            if _refused:
                details = "; ".join(
                    f"{candidate.candidate_hash}: {verdict.reason}"
                    for candidate, verdict in _refused
                )
                raise GovernanceMCPError(
                    f"adept_oracle_run refused: {len(_refused)} frozen candidate(s) "
                    f"are not APG-admissible (the ADEPT/pysimm build would "
                    f"FATAL-crash) — {details}. Re-freeze without them."
                )

        tool_calls: list[ToolCallRecord] = []
        # Record the round
        seal = request.frozen_arm.frozen_content_hash
        round_evidence[seal] = _RoundEvidence(
            claim_spec=effective,
            authorized=list(authorized),
            collected={},
            rung_index=bound_rung,
        )
        if not persist():
            round_evidence.pop(seal, None)
            raise GovernanceMCPError(
                "adept_oracle_run refused: could not durably persist the pending round to the round "
                "registry (disk write failed) — refusing to submit MD jobs a restarted server could "
                "not track. Retry once the run's audit directory is writable."
            )
        # Submit all candidates
        from .gated_oracle import SubmitOutcome

        n_authorized = len(authorized)
        outcomes: object = None
        _submit_all = getattr(oracle, "submit_all", None)
        if callable(_submit_all):
            try:
                outcomes = _submit_all(candidates=list(authorized), claim_spec=effective)
            except Exception:  # noqa: BLE001
                outcomes = []
        if isinstance(outcomes, list) and all(isinstance(o, SubmitOutcome) for o in outcomes):
            confirmed_hashes = {o.candidate_hash for o in outcomes if o.submitted}
        else:
            confirmed_hashes = {c.candidate_hash for c in authorized}
        n_submitted = len(confirmed_hashes)
        n_failed = max(0, n_authorized - n_submitted)
        # Record one submission per candidate
        for candidate in authorized:
            is_submitted = candidate.candidate_hash in confirmed_hashes
            call = record_tool_call(
                spec=ADEPT_ORACLE_TOOLSPEC,
                inputs={"candidate": candidate, "claim_spec": effective},
                run=lambda candidate=candidate, is_submitted=is_submitted: (
                    _submit_one_for_provenance(candidate, submitted=is_submitted)
                ),
            )
            tool_calls.append(call.record)
        return OracleSubmitResult(
            frozen_content_hash=seal,
            n_submitted=n_submitted,
            tool_calls=tool_calls,
            n_failed=n_failed,
        )

    return _handle_oracle


def _submit_one_for_provenance(
    candidate: CandidateRecord, *, submitted: bool
) -> dict[str, str]:
    """Record one candidate's submission."""
    return {
        "candidate_hash": candidate.candidate_hash,
        "status": "submitted" if submitted else "submit_failed",
    }


def _make_oracle_collect_handler(
    oracle: Oracle,
    round_evidence: dict[str, _RoundEvidence],
    *,
    claim_spec: ClaimSpec | None = None,
    persist: Callable[[], None] = lambda: None,
    matcher: StructureMatcher | None = None,
    typing_preflight: TypingDryRun | None = None,
    ladder_state: "_LadderState | None" = None,
    verdict_dir: Path | None = None,
) -> Callable[[Any], OracleCollectResult]:
    """Build the ``adept_oracle_collect`` handler, which checks the open jobs once."""

    def _handle(payload: dict[str, Any]) -> OracleCollectResult:
        if getattr(oracle, "DISABLES_CERTIFICATION", False):
            raise UnavailableInThisMode(
                "adept_oracle_collect refused: this server runs NO verification MD "
                "(search / raw-measure mode) — use the raw adept_* measurement tools."
            )
        _require_payload_keys(payload, tool="adept_oracle_collect")
        seal = payload.get("frozen_content_hash")
        evidence = round_evidence.get(seal) if isinstance(seal, str) else None
        if evidence is None:
            raise UnknownSealRefusal(
                "adept_oracle_collect refused: no submitted oracle round for this "
                "frozen_content_hash in this session. Run adept_oracle_run on a frozen batch "
                "FIRST, then collect its results."
            )

        # A certified round does not change any more
        if _round_is_certified(seal, ladder_state=ladder_state, verdict_dir=verdict_dir):
            n_failed_frozen = sum(
                1 for arts in evidence.collected.values() if _stage_list_is_failure(arts)
            )
            return OracleCollectResult(
                frozen_content_hash=str(seal),
                n_total=evidence.n_total,
                n_done=len(evidence.collected),
                n_pending=len(evidence.pending_hashes),
                n_failed=n_failed_frozen,
                tool_calls=[],
            )

        tool_calls: list[ToolCallRecord] = []
        # Open candidates again that the grant refused or whose results could not be read
        from .gated_oracle import GRANT_DENIED_LABEL as _GRANT_DENIED

        _RETRYABLE = (_GRANT_DENIED, "infra_results_unreadable")

        _denied_retry = {
            chash
            for chash, stages in evidence.collected.items()
            if stages
            and all(
                str(getattr(stage, "failure_label", "") or "").startswith(_RETRYABLE)
                for stage in stages
            )
        }
        if _denied_retry:
            evidence = _RoundEvidence(
                claim_spec=evidence.claim_spec,
                authorized=evidence.authorized,
                collected={
                    chash: stages
                    for chash, stages in evidence.collected.items()
                    if chash not in _denied_retry
                },
                exec_provs=evidence.exec_provs,
                rung_index=evidence.rung_index,
            )
            round_evidence[seal] = evidence
        # Check each open candidate once
        by_hash = {c.candidate_hash: c for c in evidence.authorized}
        newly_collected: dict[str, list[StageArtifact]] = {}
        if evidence.pending_hashes and matcher is None:
            raise GovernanceMCPError(
                "adept_oracle_collect refused: this server has no injected "
                "StructureMatcher, so the APG admission gate cannot re-check the "
                "pending candidates before the drain (re-)submits — declaring the "
                "check unavailable (build the server with matcher=...) instead of "
                "draining an unscreened round."
            )
        pending_admissible: list[CandidateRecord] = []
        for chash in evidence.pending_hashes:
            candidate = by_hash[chash]
            if not check_apg_admission(
                candidate, matcher=matcher, typing_preflight=typing_preflight
            ).admissible:
                newly_collected[chash] = [synth_infra_stage(candidate)]
            else:
                pending_admissible.append(candidate)
        # Submit open candidates that have no job yet
        _sweep_submit = getattr(oracle, "submit_all", None)
        if pending_admissible and callable(_sweep_submit):
            try:
                _sweep_submit(
                    candidates=list(pending_admissible), claim_spec=evidence.claim_spec
                )
            except Exception:  # noqa: BLE001
                logger.exception("adept_oracle_collect: pre-drain submit sweep failed")
        for candidate in pending_admissible:
            chash = candidate.candidate_hash
            call = record_tool_call(
                spec=ADEPT_ORACLE_TOOLSPEC,
                inputs={"candidate": candidate, "claim_spec": evidence.claim_spec},
                run=lambda candidate=candidate: _validated_collect_once(
                    oracle, candidate, evidence.claim_spec
                ),
            )
            tool_calls.append(call.record)
            if call.record.status is ToolCallStatus.OK:
                if call.output is not None:
                    newly_collected[chash] = call.output
            else:
                # A failed check counts as a failed stage
                newly_collected[chash] = [synth_infra_stage(candidate)]

        newly_provs: dict[str, ExecutionProvenanceRecord] = {}
        prov_probe = getattr(oracle, "execution_provenance", None)
        if callable(prov_probe) and newly_collected:
            for chash in newly_collected:
                try:
                    rec = prov_probe(chash)
                except Exception:  # noqa: BLE001
                    rec = None
                if isinstance(rec, ExecutionProvenanceRecord) and rec.candidate_hash == chash:
                    newly_provs[chash] = rec

        # Store the new results
        if newly_collected:
            current = round_evidence.get(seal)
            if isinstance(current, _RoundEvidence):
                merged = {**current.collected, **newly_collected}
                round_evidence[seal] = _RoundEvidence(
                    claim_spec=current.claim_spec,
                    authorized=current.authorized,
                    collected=merged,
                    exec_provs={**current.exec_provs, **newly_provs},
                    rung_index=current.rung_index,
                )
        if newly_collected or _denied_retry:
            persist()
        final = round_evidence.get(seal)
        if not isinstance(final, _RoundEvidence):
            final = evidence
        n_failed = sum(
            1 for arts in final.collected.values() if _stage_list_is_failure(arts)
        )
        return OracleCollectResult(
            frozen_content_hash=str(seal),
            n_total=final.n_total,
            n_done=len(final.collected),
            n_pending=len(final.pending_hashes),
            n_failed=n_failed,
            tool_calls=tool_calls,
        )

    return _handle


def _validated_collect_once(
    oracle: Oracle, candidate: CandidateRecord, claim_spec: ClaimSpec
) -> list[StageArtifact] | None:
    """Collect once and check that the returned stages belong to the candidate."""
    submitted_hash = candidate.candidate_hash
    result = oracle.collect_once(candidate=candidate.model_copy(deep=True), claim_spec=claim_spec)
    if result is None:
        return None
    if not isinstance(result, list) or not result:
        kind = type(result).__name__
        size = len(result) if isinstance(result, list) else "n/a"
        raise TypeError(
            f"oracle collect returned {kind} (len={size}); "
            "expected None (pending) or a non-empty list[StageArtifact]"
        )
    for idx, art in enumerate(result):
        if not isinstance(art, StageArtifact):
            raise TypeError(
                f"oracle collect output element {idx} is {type(art).__name__}, "
                "expected StageArtifact"
            )
        if art.candidate_hash != submitted_hash:
            raise ValueError(
                f"oracle collect output element {idx} carries candidate_hash "
                f"{art.candidate_hash!r}, which does not match the submitted "
                f"candidate_hash {submitted_hash!r} (mislabeled / fabricated artifact)"
            )
    return result


def _stage_list_is_failure(artifacts: list[StageArtifact]) -> bool:
    """True if any stage failed."""
    return any(
        getattr(a, "status", None) is StageStatus.FAILED
        for a in artifacts
        if isinstance(a, StageArtifact)
    )


def _make_adept_capabilities_handler(
    raw_lane_available: bool = True,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``adept_capabilities`` handler, which lists methods and properties."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        return record_tool_call(
            spec=ADEPT_CAPABILITIES_TOOLSPEC,
            inputs={},
            run=lambda: adept_capabilities(raw_lane_available=raw_lane_available),
        )

    return _handle


def _make_adept_submit_handler(
    *,
    adept_executor: AdeptExecutor | None,
    adept_submission_authorizer: AdeptSubmissionAuthorizer | None,
    adept_submission_reserver: AdeptSubmissionReserver | None,
    adept_submission_refunder: AdeptSubmissionRefunder | None,
    adept_submission_ledger: Any | None,
    measurement_batches: dict[str, AdeptMeasurementBatch],
    raw_submitted_canonical_keys: set[str],
    frozen_canonical_keys: set[str],
    raw_submission_cache: dict[str, str],
    adept_lane_ledger: AdeptLaneLedger | None,
    persist_batches: Callable[[], bool] = lambda: True,
    submission_admission: (
        Callable[[CandidateRecord, bool, bool], AdmissionVerdict] | None
    ) = None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``adept_submit`` handler, which submits raw measurements."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        executor = _require(adept_executor, tool="adept_submit", name="adept_executor")
        _require_payload_keys(payload, tool="adept_submit")

        def _submit() -> AdeptMeasurementBatch:
            if submission_admission is None:
                raise GovernanceMCPError(
                    "adept_submit refused: this server has no injected "
                    "StructureMatcher, so the APG admission gate cannot run — "
                    "declaring the check unavailable (build the server with "
                    "matcher=...) instead of submitting an unscreened candidate."
                )
            request = _coerce_adept_measurement_request(payload)
            properties = resolve_property_requests(request.property_requests)
            pending_keys = _raw_measurement_lane_keys(request)
            if not persist_batches():
                raise GovernanceMCPError(
                    "adept_submit refused: the raw ADEPT batch registry could not be "
                    "persisted — refusing to submit jobs a restarted server could not track."
                )
            # Check the grant
            if adept_lane_ledger is not None and adept_submission_authorizer is not None:
                for rec in request.candidate_records:
                    adept_submission_authorizer(rec, properties)
            if adept_lane_ledger is not None:
                # Reserve the candidates for raw measurement
                if pending_keys and not adept_lane_ledger.reserve_raw_pending(pending_keys):
                    raise GovernanceMCPError(
                        "adept_submit refused: canonical polymer(s) are already frozen; "
                        "keep raw measurement and "
                        "certification separate."
                    )
            else:
                frozen_overlap = sorted(k for k in pending_keys if k in frozen_canonical_keys)
                if frozen_overlap:
                    raise GovernanceMCPError(
                        "adept_submit refused: canonical polymer(s) are already frozen; "
                        "keep raw measurement and "
                        "certification separate."
                    )
            try:
                batch = submit_measurement_batch(
                    executor,
                    request,
                    submission_authorizer=adept_submission_authorizer,
                    submission_reserver=adept_submission_reserver,
                    submission_refunder=adept_submission_refunder,
                    submission_ledger=adept_submission_ledger,
                    submission_cache=raw_submission_cache,
                    submission_admission=submission_admission,
                )
            except Exception:
                if adept_lane_ledger is not None and pending_keys:
                    adept_lane_ledger.clear_raw_pending(pending_keys)
                raise
            if adept_lane_ledger is not None:
                submitted_keys = {job.canonical_key for job in batch.jobs}
                unsubmitted_keys = pending_keys - submitted_keys
                if submitted_keys:
                    try:
                        if unsubmitted_keys:
                            adept_lane_ledger.clear_raw_pending(unsubmitted_keys)
                        adept_lane_ledger.mark_raw(submitted_keys)
                        batch.lane_ledger_status = "recorded"
                    except Exception:  # noqa: BLE001
                        batch.lane_ledger_status = "write_failed"
                else:
                    if pending_keys:
                        adept_lane_ledger.clear_raw_pending(pending_keys)
                    batch.lane_ledger_status = "no_submitted_jobs"
            return batch

        result = _record_tool_call_surfacing_refusals(
            spec=ADEPT_SUBMIT_TOOLSPEC,
            inputs={"measurement_request": payload},
            run=_submit,
        )
        if result.record.status is ToolCallStatus.OK and type(result.output) is AdeptMeasurementBatch:
            measurement_batches[result.output.batch_id] = result.output
            raw_submitted_canonical_keys.update(job.canonical_key for job in result.output.jobs)
            # Save the batch
            persist_batches()
        return result

    return _handle


def _make_adept_status_handler(
    *,
    adept_executor: AdeptExecutor | None,
    measurement_batches: dict[str, AdeptMeasurementBatch],
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``adept_status`` handler, which reports job states."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        executor = _require(adept_executor, tool="adept_status", name="adept_executor")
        _require_payload_keys(payload, tool="adept_status")
        return _record_tool_call_surfacing_refusals(
            spec=ADEPT_STATUS_TOOLSPEC,
            inputs={"batch_id": payload.get("batch_id")},
            run=lambda: measurement_status(
                executor,
                _measurement_batch_from_payload(
                    payload, measurement_batches, tool="adept_status"
                ),
            ),
        )

    return _handle


def _make_adept_collect_handler(
    *,
    adept_executor: AdeptExecutor | None,
    measurement_batches: dict[str, AdeptMeasurementBatch],
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``adept_collect`` handler, which returns measured values."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        executor = _require(adept_executor, tool="adept_collect", name="adept_executor")
        _require_payload_keys(payload, tool="adept_collect")
        return _record_tool_call_surfacing_refusals(
            spec=ADEPT_COLLECT_TOOLSPEC,
            inputs={"batch_id": payload.get("batch_id")},
            run=lambda: collect_measurement_results(
                executor,
                _measurement_batch_from_payload(
                    payload, measurement_batches, tool="adept_collect"
                ),
            ),
        )

    return _handle


def _make_adept_logs_handler(
    *,
    adept_executor: AdeptExecutor | None,
    measurement_batches: dict[str, AdeptMeasurementBatch],
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``adept_logs`` handler, which returns job logs."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        executor = _require(adept_executor, tool="adept_logs", name="adept_executor")
        _require_payload_keys(payload, tool="adept_logs")
        return _record_tool_call_surfacing_refusals(
            spec=ADEPT_LOGS_TOOLSPEC,
            inputs={
                "batch_id": payload.get("batch_id"),
                "job_id": payload.get("job_id"),
            },
            run=lambda: measurement_logs(
                executor,
                _measurement_batch_from_payload(
                    payload, measurement_batches, tool="adept_logs"
                ),
                job_id=(
                    payload.get("job_id")
                    if isinstance(payload.get("job_id"), str)
                    else None
                ),
            ),
        )

    return _handle


def _measurement_batch_from_payload(
    payload: dict[str, Any],
    measurement_batches: dict[str, AdeptMeasurementBatch],
    *,
    tool: str,
) -> AdeptMeasurementBatch:
    batch_id = payload.get("batch_id")
    if not isinstance(batch_id, str):
        raise MCPToolInputError(tool, ["batch_id"])
    batch = measurement_batches.get(batch_id)
    if batch is None:
        raise UnknownBatchRefusal(
            "unknown ADEPT measurement batch_id; call adept_submit first"
        )
    return batch


def _make_certify_round_handler(
    round_evidence: dict[str, _RoundEvidence],
    *,
    server_claim_spec: ClaimSpec | None = None,
    ladder_state: _LadderState | None = None,
    persist: Callable[[], bool] | None = None,
    rel_std_max: float = DEFAULT_REL_STD_MAX,
    verdict_dir: Path | None = None,
    certification_disabled: bool = False,
    synthetic_oracle: bool = False,
    mode: str = "",
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``certify_round`` handler, which judges a finished round."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        # No certification in this mode
        if certification_disabled:
            raise UnavailableInThisMode(
                "certify_round refused: this server runs NO certification "
                "(search / raw-measure mode)."
            )
        # The objective must be fixed on the server
        if server_claim_spec is None and ladder_state is None:
            raise GovernanceMCPError(
                "certify_round refused: this server has no fixed claim_spec — the "
                "discovery objective must be fixed server-side to certify a round "
                "(build the server with claim_spec=...)."
            )
        # Check the payload
        _require_payload_keys(payload, tool="certify_round")
        seal = payload.get("frozen_content_hash")
        evidence = round_evidence.get(seal) if isinstance(seal, str) else None
        if evidence is None:
            raise UnknownSealRefusal(
                "certify_round refused: no recorded oracle run for this "
                "frozen_content_hash in this session. Freeze a batch and run "
                "adept_oracle_run on it BEFORE certifying the round — a seal with no "
                "server-recorded verifier evidence cannot be certified."
            )
        # All results must be in
        if not evidence.is_complete:
            n_pending = len(evidence.pending_hashes)
            raise ResultsNotReadyRefusal(
                "certify_round refused: results not ready — "
                f"{n_pending} of {evidence.n_total} candidates still pending; "
                "call adept_oracle_collect until done.",
                n_pending=n_pending,
                n_total=evidence.n_total,
            )
        # Judge the round against the target it was submitted for
        if ladder_state is not None:
            bound = evidence.rung_index
            if not isinstance(bound, int) or not (0 <= bound < ladder_state.n_rungs):
                raise GovernanceMCPError(
                    "certify_round refused: this round's bound rung index is outside "
                    "the server's claim ladder — refusing (re-run the "
                    "round under the active rung)."
                )
            adjudication_spec = ladder_state.ladder.rungs[bound]
            rung_provenance = {
                "rung_index": bound,
                "rung_claim_spec_hash": claim_spec_canonical_hash(adjudication_spec),
                "ladder_hash": ladder_canonical_hash(ladder_state.ladder),
                "n_rungs": ladder_state.n_rungs,
            }
        else:
            adjudication_spec = server_claim_spec
            rung_provenance = {}
        result = record_tool_call(
            spec=CERTIFY_ROUND_TOOLSPEC,
            inputs={"frozen_content_hash": seal},
            run=lambda: certify_frozen_batch(
                adjudication_spec,
                seal,
                evidence.members,
                rel_std_max=rel_std_max,
                exec_provs=evidence.exec_provs,
                synthetic_oracle=synthetic_oracle,
                mode=mode,
                **rung_provenance,
            ),
        )
        # Add the result to the history
        if (
            ladder_state is not None
            and result.record.status is ToolCallStatus.OK
            and isinstance(result.output, RoundVerdict)
        ):
            if ladder_state.record(seal, evidence.rung_index, result.output.certified):
                if persist is not None:
                    persist()
        # Judge the round against the higher targets too
        supplementary: list[tuple[int, RoundVerdict]] = []
        if (
            ladder_state is not None
            and result.record.status is ToolCallStatus.OK
            and isinstance(result.output, RoundVerdict)
            and result.output.certified
            and isinstance(evidence.rung_index, int)
        ):
            _sup_rung = evidence.rung_index + 1
            while _sup_rung < ladder_state.n_rungs:
                sup_verdict = certify_frozen_batch(
                    ladder_state.ladder.rungs[_sup_rung],
                    seal,
                    evidence.members,
                    rel_std_max=rel_std_max,
                    exec_provs=evidence.exec_provs,
                    rung_index=_sup_rung,
                    rung_claim_spec_hash=claim_spec_canonical_hash(
                        ladder_state.ladder.rungs[_sup_rung]
                    ),
                    ladder_hash=ladder_canonical_hash(ladder_state.ladder),
                    n_rungs=ladder_state.n_rungs,
                    synthetic_oracle=synthetic_oracle,
                    mode=mode,
                )
                if not sup_verdict.certified:
                    break
                ladder_state.record(f"{seal}@rung{_sup_rung}", _sup_rung, True)
                supplementary.append((_sup_rung, sup_verdict))
                _sup_rung += 1
            if supplementary and persist is not None:
                persist()
        # Report every target that the round reached
        if (
            ladder_state is not None
            and result.record.status is ToolCallStatus.OK
            and isinstance(result.output, RoundVerdict)
        ):
            from dataclasses import replace as _dc_replace

            earned: list[int] = []
            if result.output.certified and isinstance(evidence.rung_index, int):
                earned.append(int(evidence.rung_index))
            earned.extend(int(_r) for _r, _v in supplementary)
            result = _dc_replace(
                result,
                output=_dc_replace(
                    result.output,
                    rungs_certified=tuple(earned),
                    ladder_complete=ladder_state.ladder_complete,
                ),
            )
        # Save the result of the round
        if (
            verdict_dir is not None
            and result.record.status is ToolCallStatus.OK
            and isinstance(result.output, RoundVerdict)
        ):
            try:
                verdict_dir.mkdir(parents=True, exist_ok=True)
                (verdict_dir / f"round_verdict_{str(seal)[:16]}.json").write_text(
                    json.dumps(_safe_round_verdict(result.output), indent=2),
                    encoding="utf-8",
                )
                for _r, _sv in supplementary:
                    (
                        verdict_dir / f"round_verdict_{str(seal)[:16]}_rung{_r}.json"
                    ).write_text(
                        json.dumps(
                            {
                                **_safe_round_verdict(_sv),
                                "supplementary_of": str(seal)[:16],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
            except Exception:  # noqa: BLE001
                pass
        return result

    return _handle


def _round_is_certified(
    seal: Any,
    *,
    ladder_state: "_LadderState | None",
    verdict_dir: Path | None,
) -> bool:
    """True if ``certify_round`` has judged this round."""
    if ladder_state is not None:
        return ladder_state.has_seal(str(seal))
    if verdict_dir is None:
        return False
    witness = verdict_dir / f"round_verdict_{str(seal)[:16]}.json"
    try:
        return (
            witness.exists()
            and json.loads(witness.read_text(encoding="utf-8")).get("seal_hash")
            == str(seal)
        )
    except Exception:  # noqa: BLE001
        return False


def _make_unseal_round_handler(
    round_evidence: dict[str, _RoundEvidence],
    *,
    server_claim_spec: ClaimSpec | None = None,
    ladder_state: _LadderState | None = None,
    verdict_dir: Path | None = None,
    certification_disabled: bool = False,
    rel_std_max: float = DEFAULT_REL_STD_MAX,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``unseal_round`` handler, which shows the category of each candidate in a
    certified round.
    """

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        if certification_disabled:
            raise UnavailableInThisMode(
                "unseal_round refused: this server runs NO certification "
                "(search / raw-measure mode) — there is nothing to unseal."
            )
        if server_claim_spec is None and ladder_state is None:
            raise GovernanceMCPError(
                "unseal_round refused: this server has no fixed claim_spec/ladder — "
                "without a server-side objective no round can have been certified."
            )
        _require_payload_keys(payload, tool="unseal_round")
        seal = payload.get("frozen_content_hash")
        evidence = round_evidence.get(seal) if isinstance(seal, str) else None
        if evidence is None:
            raise UnknownSealRefusal(
                "unseal_round refused: no recorded oracle round for this "
                "frozen_content_hash on this server."
            )
        certified = _round_is_certified(
            seal, ladder_state=ladder_state, verdict_dir=verdict_dir
        )
        if not certified:
            raise RoundNotCertifiedRefusal(
                "unseal_round refused: this round has not been certified — per-round "
                "blindness holds until certify_round seals the verdict."
            )
        if ladder_state is not None:
            bound = evidence.rung_index
            if not isinstance(bound, int) or not (0 <= bound < ladder_state.n_rungs):
                bound = 0
            rung_specs = list(ladder_state.ladder.rungs)
        else:
            bound = 0
            rung_specs = [server_claim_spec]

        def _run() -> UnsealRoundResult:
            per_rung = [
                candidate_statuses(
                    spec_r,
                    evidence.members,
                    rel_std_max=rel_std_max,
                    exec_provs=evidence.exec_provs,
                )
                for spec_r in rung_specs
            ]
            outcomes: dict[str, dict[str, Any]] = {}
            for cand_hash, status in per_rung[bound].items():
                highest = -1
                for r, statuses in enumerate(per_rung):
                    if statuses.get(cand_hash) == CertificateStatus.HIT.value:
                        highest = r
                outcomes[cand_hash] = {"status": status, "highest_rung_hit": highest}
            return UnsealRoundResult(
                seal=str(seal),
                rung_index=bound,
                n_rungs=len(rung_specs),
                outcomes=outcomes,
            )

        return record_tool_call(
            spec=UNSEAL_ROUND_TOOLSPEC,
            inputs={"frozen_content_hash": seal},
            run=_run,
        )

    return _handle


_RAW_MEASUREMENT_TOOLS: tuple[str, ...] = (
    "adept_capabilities",
    "adept_submit",
    "adept_status",
    "adept_collect",
)
_DISCOVER_CERTIFICATE_TOOLS: tuple[str, ...] = (
    "candidate_eligibility",
    "freeze",
    "adept_oracle_run",
    "adept_oracle_collect",
    "certify_round",
)
_DISCOVER_VERIFIER_TOOLS: tuple[str, ...] = (
    "candidate_eligibility",
    "freeze",
    "adept_oracle_run",
    "adept_oracle_collect",
)
_DISCOVER_RAW_TOOLS: tuple[str, ...] = ("candidate_eligibility", *_RAW_MEASUREMENT_TOOLS)
_DISCOVER_SCREEN_TOOLS: tuple[str, ...] = ("candidate_eligibility", "gnn_screen")
_VERIFY_CERTIFICATE_TOOLS: tuple[str, ...] = (
    "freeze",
    "adept_oracle_run",
    "adept_oracle_collect",
    "certify_round",
)
_VERIFY_VERIFIER_TOOLS: tuple[str, ...] = (
    "freeze",
    "adept_oracle_run",
    "adept_oracle_collect",
)
_GENERATE_TOOLS: tuple[str, ...] = ("generate",)
_GENERATE_AND_MEASURE_TOOLS: tuple[str, ...] = ("generate", *_RAW_MEASUREMENT_TOOLS)
_SCREEN_TOOLS: tuple[str, ...] = ("candidate_eligibility", "gnn_screen")
_SCREEN_AND_MEASURE_TOOLS: tuple[str, ...] = (
    "candidate_eligibility",
    "gnn_screen",
    *_RAW_MEASUREMENT_TOOLS,
)

_ALLOWED_PLAN_TOOL_SEQUENCES: dict[TaskKind, frozenset[tuple[str, ...]]] = {
    TaskKind.DISCOVER: frozenset(
        {
            _DISCOVER_CERTIFICATE_TOOLS,
            _DISCOVER_VERIFIER_TOOLS,
            _DISCOVER_RAW_TOOLS,
            _DISCOVER_SCREEN_TOOLS,
        }
    ),
    TaskKind.SCREEN: frozenset({_SCREEN_TOOLS, _SCREEN_AND_MEASURE_TOOLS}),
    TaskKind.VERIFY_CANDIDATES: frozenset(
        {_VERIFY_CERTIFICATE_TOOLS, _VERIFY_VERIFIER_TOOLS, _RAW_MEASUREMENT_TOOLS}
    ),
    TaskKind.GENERATE_CANDIDATES: frozenset(
        {_GENERATE_TOOLS, _GENERATE_AND_MEASURE_TOOLS}
    ),
    TaskKind.MEASURE_CANDIDATES: frozenset({_RAW_MEASUREMENT_TOOLS}),
}


def _recommended_tools_for_task(task: TaskSpec, *, certifies: bool) -> tuple[str, ...]:
    """The suggested order of tools for a task."""

    outputs = set(task.output_requests)
    wants_raw = OutputRequest.MEASURED_PROPERTIES in outputs
    wants_verifier = OutputRequest.VERIFIER_EVIDENCE in outputs

    if task.task_kind is TaskKind.MEASURE_CANDIDATES:
        return _RAW_MEASUREMENT_TOOLS
    if task.task_kind is TaskKind.GENERATE_CANDIDATES:
        return _GENERATE_AND_MEASURE_TOOLS if wants_raw else _GENERATE_TOOLS
    if task.task_kind is TaskKind.SCREEN:
        return _SCREEN_AND_MEASURE_TOOLS if wants_raw else _SCREEN_TOOLS
    if task.task_kind is TaskKind.VERIFY_CANDIDATES:
        if certifies:
            return _VERIFY_CERTIFICATE_TOOLS
        if wants_verifier:
            return _VERIFY_VERIFIER_TOOLS
        return _RAW_MEASUREMENT_TOOLS
    if task.task_kind is TaskKind.DISCOVER:
        if certifies:
            return _DISCOVER_CERTIFICATE_TOOLS
        if wants_verifier:
            return _DISCOVER_VERIFIER_TOOLS
        if wants_raw:
            return _DISCOVER_RAW_TOOLS
        return _DISCOVER_SCREEN_TOOLS
    return ()


def _safe_recommended_tools(kind: TaskKind, value: object) -> list[str]:
    """Return ``value`` only if it is a known tool sequence."""

    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return []
    seq = tuple(value)
    if seq not in _ALLOWED_PLAN_TOOL_SEQUENCES.get(kind, frozenset()):
        return []
    return list(seq)


def _plan_from_task(task: TaskSpec) -> dict[str, Any]:
    """Build the plan for a ``TaskSpec``."""
    certifies = (
        (task.claim_spec is not None or task.claim_ladder is not None)
        and OutputRequest.CERTIFICATES in task.output_requests
    )
    if task.claim_ladder is not None:
        claim_spec_hash: str | None = claim_spec_canonical_hash(task.claim_ladder.rungs[0])
        claim_ladder_hash: str | None = ladder_canonical_hash(task.claim_ladder)
    else:
        claim_spec_hash = (
            claim_spec_canonical_hash(task.claim_spec)
            if task.claim_spec is not None
            else None
        )
        claim_ladder_hash = None
    return {
        "task_kind": task.task_kind.value,
        "certifies": certifies,
        "recommended_tools": list(_recommended_tools_for_task(task, certifies=certifies)),
        "claim_spec_hash": claim_spec_hash,
        "claim_ladder_hash": claim_ladder_hash,
        "budget": {
            "max_candidates": task.budget.max_candidates,
            "max_oracle_submissions": task.budget.max_oracle_submissions,
            "allow_crc": task.budget.allow_crc,
            "is_request_not_authorization": True,
        },
    }


def _make_plan_task_handler() -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``plan_task`` handler, which checks a ``TaskSpec`` and returns a plan."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        _require_payload_keys(payload, tool="plan_task")
        return _record_tool_call_surfacing_refusals(
            spec=PLAN_TASK_TOOLSPEC,
            inputs={"task_spec": payload},
            run=lambda: _plan_from_task(_coerce(TaskSpec, payload)),
        )

    return _handle


@dataclass(frozen=True)
class ServerInfo:
    """What the server reports about itself."""

    mode: str
    oracle: str
    synthetic_oracle: bool
    universe_size: int
    gnn_screen_available: bool
    generate_available: bool
    # Hash of the loaded claim_spec, or ""
    claim_spec_hash: str = ""
    # MD jobs used and left under the grant
    budget_used: int = 0
    budget_remaining: int = 0
    # Hash of the targets and the active one
    ladder_hash: str = ""
    active_rung_index: int = 0
    n_rungs: int = 1
    rung_claim_spec_hashes: tuple[str, ...] = ()
    # Highest target reached
    highest_certified_rung: int = -1
    ladder_complete: bool = False


def _effective_oracle(oracle: Any) -> Any:
    """The innermost oracle behind the wrappers."""
    seen: set[int] = set()
    current = oracle
    while True:
        inner = getattr(current, "_inner", None)
        if inner is None or id(inner) in seen:
            return current
        seen.add(id(inner))
        current = inner


def _budget_snapshot_from_chain(oracle: Any) -> tuple[int, int]:
    """The number of MD jobs used and allowed, as ``(used, cap)``."""
    seen: set[int] = set()
    current = oracle
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        snap = getattr(current, "budget_snapshot", None)
        if callable(snap):
            try:
                used, cap = snap()
                return max(0, int(used)), max(0, int(cap))
            except Exception:  # noqa: BLE001
                return 0, 0
        current = getattr(current, "_inner", None)
    return 0, 0


def _derive_server_info(
    *,
    oracle: Any,
    universe: list[CandidateRecord] | None,
    surrogate: Surrogate | None,
    generator: GeneratorClient | None,
    claim_spec: ClaimSpec | None = None,
    ladder_state: _LadderState | None = None,
    budget_snapshot: Callable[[], tuple[int, int]] | None = None,
) -> ServerInfo:
    """Build ``ServerInfo`` from the running server."""
    from .oracle_stub import StubOracle

    effective = _effective_oracle(oracle)
    synthetic = isinstance(effective, StubOracle)
    declared = getattr(effective, "SERVER_INFO_MODE", None)
    mode = declared if declared in ("search", "raw") else ("demo" if synthetic else "real")
    if budget_snapshot is not None:
        try:
            budget_used, budget_cap = budget_snapshot()
            budget_used, budget_cap = max(0, int(budget_used)), max(0, int(budget_cap))
        except Exception:  # noqa: BLE001
            budget_used, budget_cap = 0, 0
    else:
        budget_used, budget_cap = _budget_snapshot_from_chain(oracle)
    if ladder_state is not None:
        effective_spec: ClaimSpec | None = ladder_state.active_spec
        ladder_hash = ladder_canonical_hash(ladder_state.ladder)
        active_idx = ladder_state.active_rung
        n_rungs = ladder_state.n_rungs
        rung_hashes = tuple(
            claim_spec_canonical_hash(r) for r in ladder_state.ladder.rungs
        )
        highest_idx = ladder_state.highest_certified_rung
        complete = ladder_state.ladder_complete
    else:
        effective_spec = claim_spec
        ladder_hash = ""
        active_idx = 0
        n_rungs = 1
        rung_hashes = ()
        highest_idx = -1
        complete = False
    return ServerInfo(
        mode=mode,
        oracle=type(effective).__name__,
        synthetic_oracle=synthetic,
        universe_size=len(universe) if isinstance(universe, list) else 0,
        gnn_screen_available=surrogate is not None,
        generate_available=generator is not None,
        budget_used=budget_used,
        budget_remaining=max(0, budget_cap - budget_used),
        claim_spec_hash=(
            claim_spec_canonical_hash(effective_spec)
            if effective_spec is not None
            else ""
        ),
        ladder_hash=ladder_hash,
        active_rung_index=active_idx,
        n_rungs=n_rungs,
        rung_claim_spec_hashes=rung_hashes,
        highest_certified_rung=highest_idx,
        ladder_complete=complete,
    )


def _make_server_info_handler(
    *,
    oracle: Any,
    universe: list[CandidateRecord] | None,
    surrogate: Surrogate | None,
    generator: GeneratorClient | None,
    claim_spec: ClaimSpec | None = None,
    ladder_state: _LadderState | None = None,
    budget_snapshot: Callable[[], tuple[int, int]] | None = None,
) -> Callable[[dict[str, Any]], ToolCallResult]:
    """Build the ``server_info`` handler."""

    def _handle(payload: dict[str, Any]) -> ToolCallResult:
        return record_tool_call(
            spec=SERVER_INFO_TOOLSPEC,
            inputs={},
            run=lambda: _derive_server_info(
                oracle=oracle,
                universe=universe,
                surrogate=surrogate,
                generator=generator,
                claim_spec=claim_spec,
                ladder_state=ladder_state,
                budget_snapshot=budget_snapshot,
            ),
        )

    return _handle


def _summarize_output(name: str, output: Any) -> tuple[int | None, str | None]:
    """Number of items and seal for the session log."""
    if name == "freeze" and type(output) is FrozenArmRecord:
        hashes = output.candidate_hashes
        n = len(hashes) if isinstance(hashes, list) else None
        return n, output.frozen_content_hash
    if name == "certify_round" and type(output) is RoundVerdict:
        n = output.n_candidates
        n_ok = n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
        return n_ok, output.seal
    if name == "unseal_round" and type(output) is UnsealRoundResult:
        outcomes = output.outcomes if isinstance(output.outcomes, dict) else {}
        return len(outcomes), output.seal
    if name == "candidate_eligibility" and type(output) is CandidateEligibilityReport:
        distinct: set[str] = set()
        for records in output.eligible_by_arena.values():
            if not isinstance(records, (list, tuple)):
                continue
            for rec in records:
                h = getattr(rec, "candidate_hash", None)
                if isinstance(h, str):
                    distinct.add(h)
        return len(distinct), None
    if name in ("resolve", "gnn_screen") and isinstance(output, list):
        return len(output), None
    if name == "resolve_count" and isinstance(output, int) and not isinstance(output, bool) and output >= 0:
        return output, None
    if name == "generate" and isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], list):
        return len(output[0]), None
    if name == "adept_submit" and type(output) is AdeptMeasurementBatch:
        return len(output.jobs), None
    if name == "adept_collect" and type(output) is AdeptMeasurementResults:
        return len(output.results), None
    if name == "adept_status" and type(output) is AdeptMeasurementStatus:
        return len(output.jobs), None
    if name == "adept_logs" and type(output) is AdeptLogs:
        return len(output.jobs), None
    return None, None


class GovernanceMCPServer:
    """The server core, independent of the MCP library."""

    def __init__(
        self,
        tools: list[GovernanceTool],
        *,
        issued_freezes: set[str] | None = None,
        round_evidence: dict[str, _RoundEvidence] | None = None,
        sink: ToolCallSink | None = None,
        synthetic: bool = False,
    ) -> None:
        for tool in tools:
            if _is_reserved_name(tool.spec.name):
                raise GovernanceMCPError(
                    f"refusing to expose reserved non-tool name {tool.spec.name!r}: "
                    "the certifier is the deterministic adjudicator, NEVER an MCP tool."
                )
        self._tools: dict[str, GovernanceTool] = {}
        for tool in tools:
            if tool.spec.name in self._tools:
                raise GovernanceMCPError(f"duplicate MCP tool {tool.spec.name!r}")
            self._tools[tool.spec.name] = tool
        self._issued_freezes: set[str] = (
            issued_freezes if issued_freezes is not None else set()
        )
        self._round_evidence: dict[str, _RoundEvidence] = (
            round_evidence if round_evidence is not None else {}
        )
        self._sink = sink
        self._synthetic = bool(synthetic)
        self._seq = 0

    @property
    def tools(self) -> list[GovernanceTool]:
        """The exposed tools in registration order."""
        return list(self._tools.values())

    @property
    def issued_freezes(self) -> frozenset[str]:
        """The seals issued in this session."""
        return frozenset(self._issued_freezes)

    def round_evidence_members(
        self, seal: str
    ) -> list[tuple[CandidateRecord, list[StageArtifact]]] | None:
        """The ``(CandidateRecord, [StageArtifact])`` pairs of a round, or ``None`` if it is
        unknown.
        """
        ev = self._round_evidence.get(seal)
        if not isinstance(ev, _RoundEvidence) or not ev.is_complete:
            return None
        return ev.members

    def tool_names(self) -> list[str]:
        """Sorted names of the exposed tools."""
        return sorted(self._tools)

    def get(self, name: str) -> GovernanceTool | None:
        return self._tools.get(name)

    def dispatch(self, name: str, payload: Any) -> Any:
        """Run the named tool on ``payload``."""
        if _is_reserved_name(name):
            raise GovernanceMCPError(
                f"{name!r} is a reserved non-tool name (the certifier/adjudicator) "
                "and is NOT a governance tool — it can never be dispatched via MCP."
            )
        tool = self._tools.get(name)
        if tool is None:
            raise GovernanceMCPError(
                f"{name!r} is not a governance tool exposed by this MCP server "
                f"(exposed: {self.tool_names()})."
            )
        try:
            result = tool.handler(payload)
        except Exception:
            self._mirror_refusal(name, payload)
            raise
        if not isinstance(result, _PROVENANCE_RESULT_TYPES):
            raise GovernanceMCPError(
                f"tool {name!r} returned a {type(result).__name__} that carries NO "
                "provenance: an exposed governance tool MUST return a ToolCallResult, "
                "OracleRunResult, OracleSubmitResult, or OracleCollectResult (the "
                "record_tool_call-backed shapes). A result without provenance is "
                "refused."
            )
        self._mirror(name, result)
        return result

    def _mirror_refusal(self, name: str, payload: Any) -> None:
        """Log a call that raised an error."""
        if self._sink is None:
            return
        try:
            from .provenance import canonical_hash
            from .tools import ToolCallRecord, ToolCallStatus

            record = ToolCallRecord(
                tool_name=safe_tool_name(name),
                tool_version="",
                input_sha256=canonical_hash(payload),
                output_sha256="",
                status=ToolCallStatus.FAILED,
            )
            self._emit_event(
                name, record, n_items=None, freeze_hash=None,
                synthetic=self._synthetic,
            )
        except Exception:  # noqa: BLE001
            logger.debug("refusal mirror failed for %s", name, exc_info=True)

    def _mirror(self, name: str, result: Any) -> None:
        """Log the records of a finished call."""
        if self._sink is None:
            return
        try:
            if isinstance(result, OracleRunResult):
                synthetic = any(
                    getattr(artifact, "synthetic", False)
                    for artifacts in result.stage_artifacts.values()
                    for artifact in artifacts
                )
                for record in result.tool_calls:
                    self._emit_event(
                        name, record, n_items=None, freeze_hash=None, synthetic=synthetic
                    )
            elif isinstance(result, (OracleSubmitResult, OracleCollectResult)):
                for record in result.tool_calls:
                    self._emit_event(
                        name, record, n_items=None, freeze_hash=None,
                        synthetic=self._synthetic,
                    )
            elif isinstance(result, ToolCallResult):
                if result.record.status is ToolCallStatus.OK:
                    n_items, freeze_hash = _summarize_output(name, result.output)
                else:
                    n_items, freeze_hash = None, None
                self._emit_event(
                    name,
                    result.record,
                    n_items=n_items,
                    freeze_hash=freeze_hash,
                    synthetic=self._synthetic,
                )
        except Exception:  # noqa: BLE001
            pass

    def _emit_event(
        self,
        name: str,
        record: ToolCallRecord,
        *,
        n_items: int | None,
        freeze_hash: str | None,
        synthetic: bool,
    ) -> None:
        event = event_from_record(
            self._seq,
            record,
            tool_name=name,
            n_items=n_items,
            freeze_hash=freeze_hash,
            synthetic=synthetic,
        )
        self._seq += 1
        self._sink.emit(event)


def build_governance_mcp(
    *,
    oracle: Oracle,
    universe: list[CandidateRecord] | None = None,
    matcher: StructureMatcher | None = None,
    surrogate: Surrogate | None = None,
    training_set: TrainingSet | None = None,
    typing_preflight: TypingDryRun | None = None,
    generator: GeneratorClient | None = None,
    arena_assignment: Any | None = None,
    adept_executor: AdeptExecutor | None = None,
    adept_submission_authorizer: AdeptSubmissionAuthorizer | None = None,
    adept_submission_reserver: AdeptSubmissionReserver | None = None,
    adept_submission_refunder: AdeptSubmissionRefunder | None = None,
    adept_submission_ledger: Any | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    claim_spec: ClaimSpec | None = None,
    claim_ladder: ClaimLadder | None = None,
    adaptive_disclosure: bool = False,
    extra_tools: list[GovernanceTool] | None = None,
    sink: ToolCallSink | None = None,
    verdict_dir: Path | None = None,
    round_registry_path: Path | None = None,
    adept_batch_registry_path: Path | None = None,
    budget_snapshot: Callable[[], tuple[int, int]] | None = None,
) -> GovernanceMCPServer:
    """Build the server with all its tools."""
    # The server needs an oracle
    _require(oracle, tool="adept_oracle_run", name="oracle")
    if adept_lane_ledger is not None and type(adept_lane_ledger) is not AdeptLaneLedger:
        raise GovernanceMCPError("adept_lane_ledger must be an exact AdeptLaneLedger")

    if claim_spec is not None and claim_ladder is not None:
        raise GovernanceMCPError(
            "refusing to build a governance MCP with BOTH claim_spec and claim_ladder: "
            "the objective is EXACTLY ONE of a fixed claim_spec or a sealed ladder."
        )
    if claim_ladder is not None and type(claim_ladder) is not ClaimLadder:
        raise GovernanceMCPError(
            f"claim_ladder must be an exact ClaimLadder, got {type(claim_ladder).__name__}"
        )
    ladder_state = _LadderState(claim_ladder) if claim_ladder is not None else None

    # Every property of the objective must be measurable
    if claim_spec is not None or ladder_state is not None:
        from .adept_primitives import _LIVE_RAW_ADEPT_PROPERTIES
        from .oracle_adept import CLAIM_TO_TYPE

        def _assert_claim_properties_live(spec: ClaimSpec, *, what: str) -> None:
            names = (
                [spec.property]
                + [c.property for c in spec.constraints]
                + [t.property for t in spec.additional_thresholds]
            )
            for prop_name in names:
                ptype = CLAIM_TO_TYPE.get(str(prop_name).strip().lower())
                if ptype is None or ptype not in _LIVE_RAW_ADEPT_PROPERTIES:
                    raise GovernanceMCPError(
                        f"refusing to build a certifying server: {what} names property "
                        f"{prop_name!r}, which does not resolve to a live ADEPT property "
                        "— the pipeline could never measure it, so a governed run would "
                        "only burn MD budget (adept_capabilities lists what is live)."
                    )

        if claim_spec is not None:
            _assert_claim_properties_live(claim_spec, what="claim_spec")
        if ladder_state is not None:
            for _idx, _rung in enumerate(ladder_state.ladder.rungs):
                _assert_claim_properties_live(_rung, what=f"claim_ladder rung {_idx}")

    if (claim_spec is not None or claim_ladder is not None) and adept_executor is not None:
        raise GovernanceMCPError(
            "refusing to build a CERTIFYING server (fixed claim_spec) with an active "
            "raw ADEPT measurement executor: blindness is STRUCTURAL — a server that "
            "adjudicates blind aggregate verdicts never also serves per-candidate "
            "property values. Run raw measurements on a separate raw server "
            "(POLYCOSCI_MCP_MODE=raw), which certifies nothing."
        )

    # Seals issued by freeze
    issued_freezes: set[str] = set()
    issued_eligibility_reports: set[str] = set()

    def _expected_eligibility_report_hash() -> str:
        if universe is None or arena_assignment is None or training_set is None:
            return ""
        try:
            report = candidate_eligibility(
                universe=universe,
                arena_assignment=arena_assignment,
                training_set=training_set,
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "eligibility report recompute failed; freeze issuer binding skipped"
            )
            return ""
        rh = getattr(report, "report_hash", "")
        return rh if isinstance(rh, str) else ""

    # Evidence of each round, by seal
    round_evidence: dict[str, _RoundEvidence] = {}

    # Load saved rounds after a restart
    from .round_registry import RoundRegistry

    _round_registry = (
        RoundRegistry(round_registry_path) if round_registry_path is not None else None
    )
    if _round_registry is not None:
        _seeded_issued, _seeded_rounds = _round_registry.load()
        issued_freezes |= _seeded_issued
        _round_rungs: dict[str, int] = {}
        if ladder_state is not None:
            ladder_state.seed(_round_registry.load_rung_ledger())
            _round_rungs = _round_registry.load_round_rungs()
        for _seal, (_cs, _auth, _coll, _provs) in _seeded_rounds.items():
            if _seal not in issued_freezes:
                continue
            if ladder_state is not None:
                # A saved round must match its target
                _bound = _round_rungs.get(_seal, 0)
                if not (0 <= _bound < ladder_state.n_rungs):
                    continue
                _rung_spec = ladder_state.ladder.rungs[_bound]
                if _cs is None or claim_spec_canonical_hash(
                    _cs
                ) != claim_spec_canonical_hash(_rung_spec):
                    continue
                round_evidence.setdefault(
                    _seal,
                    _RoundEvidence(
                        claim_spec=_cs,
                        authorized=_auth,
                        collected=_coll,
                        exec_provs=_provs,
                        rung_index=_bound,
                    ),
                )
                continue
            if claim_spec is not None and (
                _cs is None
                or claim_spec_canonical_hash(_cs) != claim_spec_canonical_hash(claim_spec)
            ):
                continue
            round_evidence.setdefault(
                _seal,
                _RoundEvidence(
                    claim_spec=_cs, authorized=_auth, collected=_coll, exec_provs=_provs
                ),
            )

    def _persist_rounds() -> bool:
        """Save the issued seals and the rounds."""
        if _round_registry is None:
            return True
        return _round_registry.persist(
            issued_freezes,
            round_evidence,
            rung_ledger=(ladder_state.history if ladder_state is not None else None),
        )

    # Raw ADEPT measurement batches keyed by batch_id.
    measurement_batches: dict[str, AdeptMeasurementBatch] = {}
    raw_submitted_canonical_keys: set[str] = set()
    frozen_canonical_keys: set[str] = set()
    raw_submission_cache: dict[str, str] = {}

    # Load saved raw batches after a restart
    from .adept_batch_registry import AdeptBatchRegistry

    _batch_registry = (
        AdeptBatchRegistry(adept_batch_registry_path)
        if adept_batch_registry_path is not None
        else None
    )
    if _batch_registry is not None:
        measurement_batches.update(_batch_registry.load())
        for _batch in measurement_batches.values():
            raw_submitted_canonical_keys.update(job.canonical_key for job in _batch.jobs)

    def _persist_batches() -> bool:
        """Save the raw measurement batches."""
        if _batch_registry is None:
            return True
        return _batch_registry.persist(measurement_batches)

    # Admission check of the raw lane
    raw_submission_admission: (
        Callable[[CandidateRecord, bool, bool], AdmissionVerdict] | None
    )
    if matcher is not None:
        _admission_matcher = matcher
        try:
            from .adapters_local import RDKitEmbedPreflight

            _embed_preflight = RDKitEmbedPreflight()
        except Exception:  # noqa: BLE001
            _embed_preflight = None

        def raw_submission_admission(
            candidate: CandidateRecord, run_apg: bool, run_dft: bool
        ) -> AdmissionVerdict:
            return check_admission(
                candidate,
                run_apg=run_apg,
                run_dft=run_dft,
                matcher=_admission_matcher,
                typing_preflight=typing_preflight,
                embed_preflight=_embed_preflight,
            )
    else:
        raw_submission_admission = None

    _cert_disabled = bool(getattr(oracle, "DISABLES_CERTIFICATION", False))

    from .oracle_stub import StubOracle as _StubOracleForLabel

    _certify_synthetic = isinstance(_effective_oracle(oracle), _StubOracleForLabel)
    _is_search_mode = (
        getattr(_effective_oracle(oracle), "SERVER_INFO_MODE", None) == "search"
    )
    builtin_tools: list[GovernanceTool] = [
        GovernanceTool(
            spec=RESOLVE_TOOLSPEC,
            handler=_make_resolve_handler(
                universe=universe,
                matcher=matcher,
                surrogate=surrogate,
                training_set=training_set,
                typing_preflight=typing_preflight,
            ),
        ),
        GovernanceTool(
            spec=RESOLVE_COUNT_TOOLSPEC,
            handler=_make_resolve_count_handler(
                universe=universe,
                matcher=matcher,
                surrogate=surrogate,
                training_set=training_set,
                typing_preflight=typing_preflight,
            ),
        ),
        GovernanceTool(
            spec=GENERATE_TOOLSPEC,
            handler=_make_generate_handler(generator=generator),
        ),
        GovernanceTool(
            spec=CANDIDATE_ELIGIBILITY_TOOLSPEC,
            handler=_make_eligibility_handler(
                universe=universe,
                arena_assignment=arena_assignment,
                training_set=training_set,
                issued_reports=issued_eligibility_reports,
            ),
        ),
        GovernanceTool(
            spec=GNN_SCREEN_TOOLSPEC,
            handler=_make_gnn_screen_handler(
                surrogate=surrogate,
                training_set=training_set,
                universe=universe,
                matcher=matcher,
                typing_preflight=typing_preflight,
                server_claim_spec=claim_spec,
                ladder_state=ladder_state,
                expose_scores=_is_search_mode,
            ),
        ),
        GovernanceTool(
            spec=MCP_ADEPT_ORACLE_TOOLSPEC,
            handler=_make_oracle_handler(
                oracle, issued_freezes, round_evidence,
                claim_spec=claim_spec, ladder_state=ladder_state,
                persist=_persist_rounds,
                matcher=matcher, typing_preflight=typing_preflight,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_ORACLE_COLLECT_TOOLSPEC,
            handler=_make_oracle_collect_handler(
                oracle, round_evidence, claim_spec=claim_spec, persist=_persist_rounds,
                matcher=matcher, typing_preflight=typing_preflight,
                ladder_state=ladder_state, verdict_dir=verdict_dir,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_CAPABILITIES_TOOLSPEC,
            handler=_make_adept_capabilities_handler(
                raw_lane_available=adept_executor is not None,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_SUBMIT_TOOLSPEC,
            handler=_make_adept_submit_handler(
                adept_executor=adept_executor,
                adept_submission_authorizer=adept_submission_authorizer,
                adept_submission_reserver=adept_submission_reserver,
                adept_submission_refunder=adept_submission_refunder,
                adept_submission_ledger=adept_submission_ledger,
                measurement_batches=measurement_batches,
                raw_submitted_canonical_keys=raw_submitted_canonical_keys,
                frozen_canonical_keys=frozen_canonical_keys,
                raw_submission_cache=raw_submission_cache,
                adept_lane_ledger=adept_lane_ledger,
                persist_batches=_persist_batches,
                submission_admission=raw_submission_admission,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_STATUS_TOOLSPEC,
            handler=_make_adept_status_handler(
                adept_executor=adept_executor,
                measurement_batches=measurement_batches,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_COLLECT_TOOLSPEC,
            handler=_make_adept_collect_handler(
                adept_executor=adept_executor,
                measurement_batches=measurement_batches,
            ),
        ),
        GovernanceTool(
            spec=ADEPT_LOGS_TOOLSPEC,
            handler=_make_adept_logs_handler(
                adept_executor=adept_executor,
                measurement_batches=measurement_batches,
            ),
        ),
        GovernanceTool(
            spec=FREEZE_TOOLSPEC,
            handler=_make_freeze_handler(
                issued_freezes,
                issued_eligibility_reports=issued_eligibility_reports,
                expected_report_hash=_expected_eligibility_report_hash,
                raw_submitted_canonical_keys=raw_submitted_canonical_keys,
                frozen_canonical_keys=frozen_canonical_keys,
                adept_lane_ledger=adept_lane_ledger,
                persist=_persist_rounds,
                matcher=matcher,
                typing_preflight=typing_preflight,
                certification_disabled=_cert_disabled,
                card_dir=verdict_dir,
            ),
        ),
        GovernanceTool(
            spec=CERTIFY_ROUND_TOOLSPEC,
            handler=_make_certify_round_handler(
                round_evidence,
                server_claim_spec=claim_spec,
                ladder_state=ladder_state,
                persist=_persist_rounds,
                verdict_dir=verdict_dir,
                certification_disabled=_cert_disabled,
                synthetic_oracle=_certify_synthetic,
                mode=("demo" if _certify_synthetic else "real"),
            ),
        ),
        GovernanceTool(
            spec=PLAN_TASK_TOOLSPEC,
            handler=_make_plan_task_handler(),
        ),
        GovernanceTool(
            spec=SERVER_INFO_TOOLSPEC,
            handler=_make_server_info_handler(
                oracle=oracle,
                universe=universe,
                surrogate=surrogate,
                generator=generator,
                claim_spec=claim_spec,
                ladder_state=ladder_state,
                budget_snapshot=budget_snapshot,
            ),
        ),
    ]
    if adaptive_disclosure:
        builtin_tools.append(
            GovernanceTool(
                spec=UNSEAL_ROUND_TOOLSPEC,
                handler=_make_unseal_round_handler(
                    round_evidence,
                    server_claim_spec=claim_spec,
                    ladder_state=ladder_state,
                    verdict_dir=verdict_dir,
                    certification_disabled=_cert_disabled,
                ),
            )
        )
    all_tools: list[GovernanceTool] = builtin_tools + list(extra_tools or [])

    # No tool may use a reserved name
    for tool in all_tools:
        if _is_reserved_name(tool.spec.name):
            raise GovernanceMCPError(
                f"refusing to build a governance MCP that exposes reserved non-tool "
                f"name {tool.spec.name!r}: the Claim Certifier is the deterministic "
                "adjudicator over artifacts and must NEVER be an MCP tool. "
                "No certificate can be called or forged "
                "through MCP."
            )

    return GovernanceMCPServer(
        all_tools,
        issued_freezes=issued_freezes,
        round_evidence=round_evidence,
        sink=sink,
        synthetic=_certify_synthetic,
    )


def _record_dict(name: str, record: ToolCallRecord) -> dict[str, Any]:
    """The hashes and status of a ``ToolCallRecord``."""
    return {
        "tool_name": safe_tool_name(name),
        "input_sha256": safe_provenance_hash(record.input_sha256),
        "output_sha256": safe_provenance_hash(record.output_sha256),
        "status": _safe_enum_value(record.status, ToolCallStatus, "failed"),
    }


def _safe_enum_value(value: object, enum_cls: type, default: str) -> str:
    """Return the value of an exact ``enum_cls`` member, else ``default``."""
    return value.value if type(value) is enum_cls else default


def _str_or_empty(value: object) -> str:
    """Return a string as it is, and anything else as an empty string."""
    return value if isinstance(value, str) else ""


# Fields of a CandidateRecord
_CANDIDATE_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "smiles",
    "canonical_smiles",
    "source",
    "candidate_hash",
)


def _dump_candidate(rec: CandidateRecord) -> dict[str, Any]:
    """The string fields of a ``CandidateRecord``."""
    return {f: getattr(rec, f) for f in _CANDIDATE_FIELDS if isinstance(getattr(rec, f, None), str)}


def _safe_candidate(obj: Any) -> Any:
    """Write out a ``CandidateRecord``; replace anything else with a placeholder."""
    if type(obj) is CandidateRecord:
        return _dump_candidate(obj)
    return {"_withheld": "non-candidate output withheld"}


_ARENA_LABEL_CHARS: frozenset[str] = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


def _safe_arena_label(value: object) -> str:
    if not isinstance(value, str):
        return "unknown_arena"
    if value == "":
        return ""
    if 1 <= len(value) <= 64 and set(value) <= _ARENA_LABEL_CHARS:
        return value
    return "unknown_arena"


def _safe_freeze_dump(record: FrozenArmRecord) -> dict[str, Any]:
    """The fields of a ``FrozenArmRecord`` that are returned."""
    hashes = record.candidate_hashes if isinstance(record.candidate_hashes, list) else []
    return {
        "arm_name": _str_or_empty(record.arm_name),
        "program_hash": safe_provenance_hash(record.program_hash),
        "candidate_hashes": [_str_or_empty(h) for h in hashes],
        "llm_model": _str_or_empty(record.llm_model),
        "prompt_hash": safe_provenance_hash(record.prompt_hash),
        "eligibility_report_hash": safe_provenance_hash(record.eligibility_report_hash),
        "arena_label": _safe_arena_label(record.arena_label),
        "rationales_hash": safe_provenance_hash(record.rationales_hash),
        "frozen_content_hash": safe_freeze_seal(record.frozen_content_hash),
    }


def _safe_eligibility_dump(report: CandidateEligibilityReport) -> dict[str, Any]:
    """The fields of an eligibility report that are returned."""
    eligible: dict[str, Any] = {}
    by_arena = report.eligible_by_arena if isinstance(report.eligible_by_arena, dict) else {}
    for arena, records in by_arena.items():
        key = _safe_arena_label(getattr(arena, "value", arena))
        items = records if isinstance(records, (list, tuple)) else []
        eligible[key] = [_safe_candidate(r) for r in items]
    n_dec = len(report.decisions) if isinstance(report.decisions, list) else 0
    return {
        "report_hash": safe_provenance_hash(report.report_hash),
        "eligible_by_arena": eligible,
        "n_decisions": n_dec,
    }


# Keys of the generation statistics
_GENERATE_STATS_KEYS: frozenset[str] = frozenset(
    {
        "requested",
        "attempted",
        "valid",
        "invalid",
        "novel",
        "duplicates",
        "known",
        "unmet",
        "capacity_exhausted",
    }
)


def _safe_stats(stats: Any) -> dict[str, Any]:
    """Keep only the known counts of the generation statistics."""
    if not isinstance(stats, dict):
        return {}
    return {
        k: v
        for k, v in stats.items()
        if isinstance(k, str)
        and k in _GENERATE_STATS_KEYS
        and (isinstance(v, bool) or (isinstance(v, int) and not isinstance(v, bool)))
    }


# Statuses that certify_round may return
_STATUS_COUNT_KEYS: frozenset[str] = frozenset(
    s.value for s in CertificateStatus if s is not CertificateStatus.INFRA_FAILURE
)


def _safe_count(value: object) -> int:
    """Return ``value`` if it is a count, else 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _safe_status_counts(counts: Any) -> dict[str, int]:
    """Keep only known statuses with positive counts."""
    if not isinstance(counts, dict):
        return {}
    return {
        k: _safe_count(v)
        for k, v in counts.items()
        if isinstance(k, str) and k in _STATUS_COUNT_KEYS and _safe_count(v) > 0
    }


def _safe_round_verdict(verdict: RoundVerdict) -> dict[str, Any]:
    """The fields of a ``RoundVerdict`` that the agent may see."""
    return {
        "seal_hash": safe_freeze_seal(verdict.seal),
        "n_candidates": _safe_count(verdict.n_candidates),
        "status_counts": _safe_status_counts(verdict.status_counts),
        "n_infra_failure": _safe_count(verdict.n_infra_failure),
        "certified": verdict.certified is True,
        "rung_index": _safe_nonneg_int(getattr(verdict, "rung_index", 0)),
        "rung_claim_spec_hash": safe_provenance_hash(
            getattr(verdict, "rung_claim_spec_hash", "")
        ),
        "ladder_hash": safe_provenance_hash(getattr(verdict, "ladder_hash", "")),
        "n_rungs": max(1, _safe_nonneg_int(getattr(verdict, "n_rungs", 1))),
        "rungs_certified": _safe_rung_index_list(
            getattr(verdict, "rungs_certified", ())
        ),
        "ladder_complete": getattr(verdict, "ladder_complete", False) is True,
        "synthetic_oracle": getattr(verdict, "synthetic_oracle", False) is True,
        "mode": (
            str(getattr(verdict, "mode", ""))
            if str(getattr(verdict, "mode", "")) in ("demo", "real")
            else ""
        ),
    }


# Budget keys that a plan may return
_PLAN_BUDGET_KEYS: frozenset[str] = frozenset(
    {"max_candidates", "max_oracle_submissions", "allow_crc", "is_request_not_authorization"}
)


def _safe_budget(value: object) -> int | None:
    """Return a budget limit if it is ``None`` or a count, else ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _safe_plan_dump(plan: dict[str, Any]) -> dict[str, Any]:
    """The fields of a plan that are returned."""
    kind = plan.get("task_kind")
    known_kind = isinstance(kind, str) and kind in {k.value for k in TaskKind}
    kind_enum = TaskKind(kind) if known_kind else None
    tools = (
        _safe_recommended_tools(kind_enum, plan.get("recommended_tools"))
        if kind_enum is not None
        else []
    )
    budget_in = plan.get("budget")
    budget_in = budget_in if isinstance(budget_in, dict) else {}
    budget_out: dict[str, Any] = {}
    for key in ("max_candidates", "max_oracle_submissions"):
        if key in _PLAN_BUDGET_KEYS:
            budget_out[key] = _safe_budget(budget_in.get(key))
    budget_out["allow_crc"] = budget_in.get("allow_crc") is True
    budget_out["is_request_not_authorization"] = True
    raw_hash = plan.get("claim_spec_hash")
    raw_ladder_hash = plan.get("claim_ladder_hash")
    return {
        "task_kind": kind if known_kind else "unknown_kind",
        "certifies": plan.get("certifies") is True,
        "recommended_tools": tools,
        "claim_spec_hash": (
            safe_provenance_hash(raw_hash) if isinstance(raw_hash, str) else None
        ),
        "claim_ladder_hash": (
            safe_provenance_hash(raw_ladder_hash)
            if isinstance(raw_ladder_hash, str)
            else None
        ),
        "budget": budget_out,
    }


def _safe_class_token(value: object) -> str:
    """Return a class name if it is a plain identifier, else ``"unknown"``."""
    if (
        isinstance(value, str)
        and 1 <= len(value) <= 64
        and value.isascii()
        and value.replace("_", "a").isalnum()
    ):
        return value
    return "unknown"


# Statuses that unseal_round may return
_UNSEAL_ALLOWED_STATUSES: frozenset[str] = frozenset(s.value for s in CertificateStatus)


def _safe_unseal_result(res: UnsealRoundResult) -> dict[str, Any]:
    """The fields of an unsealed round that are returned."""
    outcomes: dict[str, Any] = {}
    raw = res.outcomes if isinstance(res.outcomes, dict) else {}
    if len(raw) > _MAX_WIRE_CANDIDATES:
        return _result_too_large(len(raw))
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        if status not in _UNSEAL_ALLOWED_STATUSES:
            continue
        rung_hit = entry.get("highest_rung_hit")
        highest = (
            rung_hit
            if isinstance(rung_hit, int)
            and not isinstance(rung_hit, bool)
            and -1 <= rung_hit < 64
            else -1
        )
        outcomes[safe_provenance_hash(key)] = {
            "status": status,
            "highest_rung_hit": highest,
        }
    return {
        "seal_hash": safe_provenance_hash(res.seal),
        "rung_index": _safe_nonneg_int(res.rung_index),
        "n_rungs": max(1, _safe_nonneg_int(res.n_rungs)),
        "n_candidates": len(outcomes),
        "outcomes": outcomes,
    }


def _safe_server_info(info: ServerInfo) -> dict[str, Any]:
    """The fields of ``ServerInfo`` that are returned."""
    try:
        n = int(info.universe_size)
    except (TypeError, ValueError, OverflowError):
        n = 0
    return {
        "mode": info.mode if info.mode in ("real", "demo", "search", "raw") else "unknown",
        "oracle": _safe_class_token(info.oracle),
        "synthetic_oracle": info.synthetic_oracle is True,
        "universe_size": max(0, n),
        "gnn_screen_available": info.gnn_screen_available is True,
        "generate_available": info.generate_available is True,
        "claim_spec_hash": safe_provenance_hash(getattr(info, "claim_spec_hash", "")),
        "budget_used": _safe_nonneg_int(getattr(info, "budget_used", 0)),
        "budget_remaining": _safe_nonneg_int(getattr(info, "budget_remaining", 0)),
        "ladder_hash": safe_provenance_hash(getattr(info, "ladder_hash", "")),
        "active_rung_index": _safe_nonneg_int(getattr(info, "active_rung_index", 0)),
        "n_rungs": max(1, _safe_nonneg_int(getattr(info, "n_rungs", 1))),
        "highest_certified_rung": _safe_rung_index_or_none(
            getattr(info, "highest_certified_rung", -1)
        ),
        "ladder_complete": getattr(info, "ladder_complete", False) is True,
        "rung_claim_spec_hashes": [
            safe_provenance_hash(h)
            for h in (getattr(info, "rung_claim_spec_hashes", ()) or ())
            if isinstance(h, str)
        ],
    }


def _safe_nonneg_int(value: object) -> int:
    """Convert to a non-negative int, or 0."""
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0


def _safe_rung_index_or_none(value: object) -> int:
    """Convert to a target index, or -1 for none."""
    try:
        return max(-1, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return -1


def _safe_rung_index_list(value: object) -> list[int]:
    """Convert to a sorted list of target indices."""
    try:
        items = list(value)  # type: ignore[arg-type]
    except TypeError:
        return []
    out: set[int] = set()
    for item in items:
        if isinstance(item, bool):
            continue
        try:
            idx = int(item)
        except (TypeError, ValueError, OverflowError):
            continue
        if idx >= 0:
            out.add(idx)
    return sorted(out)


# Largest number of candidates in one result
_MAX_WIRE_CANDIDATES = 2000
# Largest number of matches that gnn_screen ranks for one card
_GNN_SCREEN_CARD_CAP = 20000


def _result_too_large(n: int) -> dict[str, Any]:
    """Message for a result that is too large to return."""
    return {
        "status": "result_too_large",
        "n_candidates": int(n),
        "limit": _MAX_WIRE_CANDIDATES,
        "message": (
            f"{int(n)} candidates exceeds the {_MAX_WIRE_CANDIDATES}-record MCP wire limit. Use "
            "gnn_screen with a `card` to get the top-k by predicted property server-side "
            f"(the card path ranks up to {_GNN_SCREEN_CARD_CAP} matches without materializing "
            "them on the wire), or submit a more selective resolve card."
        ),
    }


def _blind_safe_output(name: str, output: Any) -> Any:
    """Prepare a tool result for the agent: only known tools and types pass."""
    if name in ("resolve", "gnn_screen"):
        if isinstance(output, list):
            if len(output) > _MAX_WIRE_CANDIDATES:
                return _result_too_large(len(output))
            return [_safe_candidate(item) for item in output]
        if (
            name == "gnn_screen"
            and isinstance(output, dict)
            and set(output) == {"records", "predicted_by_hash"}
            and isinstance(output.get("records"), list)
            and isinstance(output.get("predicted_by_hash"), dict)
        ):
            records = output["records"]
            if len(records) > _MAX_WIRE_CANDIDATES:
                return _result_too_large(len(records))
            predicted = {
                safe_provenance_hash(k): (float(v) if isinstance(v, (int, float)) else None)
                for k, v in output["predicted_by_hash"].items()
            }
            return {
                "records": [_safe_candidate(item) for item in records],
                "predicted_by_hash": predicted,
            }
        return {"_withheld": f"{name} expected a candidate list (withheld)"}
    if name == "candidate_eligibility":
        if type(output) is CandidateEligibilityReport:
            by_arena = (
                output.eligible_by_arena
                if isinstance(output.eligible_by_arena, dict)
                else {}
            )
            total = sum(
                len(v) for v in by_arena.values() if type(v) is list or type(v) is tuple
            )
            if total > _MAX_WIRE_CANDIDATES:
                return _result_too_large(total)
            return _safe_eligibility_dump(output)
        return {"_withheld": "candidate_eligibility expected a report (withheld)"}
    if name == "freeze":
        if type(output) is FrozenArmRecord:
            return _safe_freeze_dump(output)
        return {"_withheld": "freeze expected a FrozenArmRecord (withheld)"}
    if name == "certify_round":
        if type(output) is RoundVerdict:
            return _safe_round_verdict(output)
        return {"_withheld": "certify_round expected a RoundVerdict (withheld)"}
    if name == "unseal_round":
        if type(output) is UnsealRoundResult:
            return _safe_unseal_result(output)
        return {"_withheld": "unseal_round expected an UnsealRoundResult (withheld)"}
    if name == "plan_task":
        if type(output) is dict:
            return _safe_plan_dump(output)
        return {"_withheld": "plan_task expected a plan dict (withheld)"}
    if name == "server_info":
        if type(output) is ServerInfo:
            return _safe_server_info(output)
        return {"_withheld": "server_info expected a ServerInfo (withheld)"}
    if name == "adept_capabilities":
        if type(output) is AdeptCapabilities:
            return output.model_dump(mode="json")
        return {"_withheld": "adept_capabilities expected AdeptCapabilities (withheld)"}
    if name == "adept_submit":
        if type(output) is AdeptMeasurementBatch:
            return output.model_dump(mode="json")
        return {"_withheld": "adept_submit expected AdeptMeasurementBatch (withheld)"}
    if name == "adept_status":
        if type(output) is AdeptMeasurementStatus:
            return output.model_dump(mode="json")
        return {"_withheld": "adept_status expected AdeptMeasurementStatus (withheld)"}
    if name == "adept_collect":
        if type(output) is AdeptMeasurementResults:
            return output.model_dump(mode="json")
        return {"_withheld": "adept_collect expected AdeptMeasurementResults (withheld)"}
    if name == "adept_logs":
        if type(output) is AdeptLogs:
            return output.model_dump(mode="json")
        return {"_withheld": "adept_logs expected AdeptLogs (withheld)"}
    if name == "generate":
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], list):
            records, stats = output
            if len(records) > _MAX_WIRE_CANDIDATES:
                return _result_too_large(len(records))
            return {
                "records": [_safe_candidate(r) for r in records],
                "stats": _safe_stats(stats),
            }
        return {"_withheld": "generate expected a (records, stats) pair (withheld)"}
    return {"_withheld": f"output of unrecognized tool {safe_tool_name(name)!r} is withheld"}


# Failure labels of the ADEPT oracle
_KNOWN_FAILURE_LABELS: frozenset[str] = frozenset(
    {"apg_failed", "opt_failed", "verifier_failed", "no_primary_value"}
)
# Labels for failures outside the simulation itself
_KNOWN_INFRA_LABELS: frozenset[str] = frozenset(
    {
        "infra_submit_failed",
        "infra_invalid_job_id",
        "infra_poll_unreachable",
        "infra_poll_exhausted",
        "infra_results_unreadable",
        "infra_md_not_submitted_gate_denied",
    }
)
_INFRA_FALLBACK_LABEL = "infra_failure"


def _safe_failure_label(label: str | None) -> str | None:
    """Return a known failure label, else a fixed placeholder."""
    if label is None:
        return None
    if label in _KNOWN_FAILURE_LABELS:
        return label
    prefix = label.split(":", 1)[0].strip()
    if prefix.startswith("infra_poll_exhausted"):
        prefix = "infra_poll_exhausted"  # drop the SGE state at the end
    if prefix in _KNOWN_INFRA_LABELS:
        return prefix
    if prefix.startswith("infra_"):
        return _INFRA_FALLBACK_LABEL
    return "unrecognized_failure_label"


# Error type names that may be shown
_SAFE_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "KeyError",
        "ValueError",
        "TypeError",
        "AttributeError",
        "RuntimeError",
        "IndexError",
        "NotImplementedError",
        "TimeoutError",
        "ValidationError",
    }
)


def _mcp_refusal(name: str, exc: Exception) -> dict[str, Any]:
    """The error that the agent receives for a failed call."""
    tool = safe_tool_name(name)
    if isinstance(exc, MCPToolInputError):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "input_invalid",
            "guidance": _input_guidance_for(name, exc.missing),
        }
    if isinstance(exc, PydanticValidationError):
        spec = _TOOL_INPUT_SPECS.get(tool)
        known: set[str] = set()
        if spec is not None:
            known = {k for k, _, _ in spec["required"]}
            known |= {k for k, _, _ in (spec.get("optional") or [])}
        bad = sorted(
            {
                str(err["loc"][0])
                for err in exc.errors()
                if err.get("loc")
            }
            & known
        )
        return {
            "tool": tool,
            "refused": True,
            "error_type": "input_invalid",
            "guidance": _input_guidance_for(name, bad),
        }
    if isinstance(exc, AdeptSubmissionRefused):
        reason = exc.reason if exc.reason in _SUBMISSION_FAILURE_MESSAGES else "submit_failed"
        guidance = _SUBMISSION_FAILURE_MESSAGES[reason]
        if reason == "candidate_not_eligible":
            guidance += (
                " — pass candidate records VERBATIM from the server's own eligible "
                "surface (candidate_eligibility / resolve / eligible_universe.json); "
                "reconstructing a record with a different `source` field silently "
                "changes its candidate_hash."
            )
        return {
            "tool": tool,
            "refused": True,
            "error_type": "submission_refused",
            "refusal_reason": reason,
            "guidance": guidance,
        }
    if isinstance(exc, UnavailableInThisMode):
        return {"tool": tool, "refused": True, "error_type": "unavailable_in_this_mode"}
    if isinstance(exc, ResultsNotReadyRefusal):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "results_not_ready",
            "n_pending": _safe_count(getattr(exc, "n_pending", 0)),
            "n_total": _safe_count(getattr(exc, "n_total", 0)),
            "guidance": (
                "the oracle round for this frozen_content_hash is not fully drained — "
                "call adept_oracle_collect repeatedly until n_pending==0, THEN "
                "certify_round. This is a drain-in-progress state, not a governance block."
            ),
        }
    if isinstance(exc, UnknownSealRefusal):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "no_round_for_seal",
            "guidance": (
                "no oracle round is recorded for this frozen_content_hash on THIS "
                "server — freeze a batch and run adept_oracle_run FIRST, then "
                "adept_oracle_collect until n_pending==0 before certify_round. Use the "
                "exact frozen_content_hash the freeze/oracle_run output returned."
            ),
        }
    if isinstance(exc, RoundNotCertifiedRefusal):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "round_not_certified",
            "guidance": (
                "this round has not been certified yet — per-round blindness holds "
                "until the verdict is sealed. Drain the round (adept_oracle_collect "
                "until n_pending==0), call certify_round, THEN unseal_round."
            ),
        }
    if isinstance(exc, UnknownBatchRefusal):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "unknown_batch_id",
            "guidance": (
                "no ADEPT measurement batch is registered under this batch_id on THIS "
                "server — use the batch_id from adept_submit's output (output.batch_id). "
                "After a restart, a batch submitted under the SAME grant reloads from the "
                "grant-derived registry automatically; a batch from a DIFFERENT grant is "
                "not visible here."
            ),
        }
    if isinstance(exc, PropertyNotScreenable):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "property_not_screenable",
            "screenable_properties": [
                str(name) for name in getattr(exc, "screenable", []) if isinstance(name, str)
            ],
            "guidance": (
                "this server's GNN surrogate has no prediction head for the requested "
                "claim property — gnn_screen is ADVISORY ranking only. For a primary "
                "property that is not screenable here, SKIP gnn_screen and freeze / "
                "measure the eligible set directly; MD certification still enforces "
                "the claim threshold."
            ),
        }
    if isinstance(exc, EligibilityReportUnknownRefusal):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "eligibility_report_unknown",
            "report_hash": safe_provenance_hash(getattr(exc, "report_hash", "")),
            "guidance": (
                "freeze could not seal: the forwarded eligibility_report_hash was "
                "never issued by THIS server's candidate_eligibility. Forward the "
                "report_hash verbatim from candidate_eligibility's output, or omit "
                "the field entirely if you hold no report."
            ),
        }
    if isinstance(exc, FreezeAdmissionRefusal):
        offenders = [
            bound
            for h in getattr(exc, "offender_hashes", [])
            if (bound := safe_provenance_hash(h))
        ]
        return {
            "tool": tool,
            "refused": True,
            "error_type": "admission_refused",
            "offending_candidate_hashes": offenders,
            "guidance": (
                "freeze refused: the listed candidate_hashes are not admissible for "
                "the MD stages a governed batch runs (structural pre-MD admission "
                "gate — e.g. an APG-unsupported motif that would FATAL-crash the "
                "pysimm build). Remove them from the batch and re-freeze the "
                "remainder. The gate of the raw measurement tools is property-aware, so a "
                "pure-DFT adept_submit of the same candidates may still be admitted."
            ),
        }
    if isinstance(exc, ServerNotReady):
        return {
            "tool": tool,
            "refused": True,
            "error_type": "not_ready",
            "guidance": str(exc),
        }
    if isinstance(exc, GovernanceMCPError):
        return {"tool": tool, "refused": True, "error_type": "governance_refused"}
    type_name = type(exc).__name__
    error_type = type_name if type_name in _SAFE_EXCEPTION_TYPES else "internal_error"
    return {"tool": tool, "refused": True, "error_type": error_type}


def mcp_tool_result(name: str, result: Any) -> dict[str, Any]:
    """The result that the agent receives for a tool call."""
    if isinstance(result, OracleRunResult) and name == "adept_oracle_run":
        submissions = [
            {
                "candidate_hash": safe_provenance_hash(candidate_hash),
                "stages": [
                    {
                        "stage": _safe_enum_value(artifact.stage, StageName, "unknown_stage"),
                        "status": _safe_enum_value(artifact.status, StageStatus, "unknown_status"),
                        "failure_label": _safe_failure_label(artifact.failure_label),
                        "synthetic": artifact.synthetic is True,
                    }
                    for artifact in artifacts
                ],
            }
            for candidate_hash, artifacts in result.stage_artifacts.items()
        ]
        return {
            "tool": safe_tool_name(name),
            "n_submissions": len(result.stage_artifacts),
            "submissions": submissions,
            "provenance": [_record_dict(name, record) for record in result.tool_calls],
            "note": (
                "verifier evidence was recorded for the deterministic certifier; "
                "per-candidate property values are withheld from the agent (blindness)."
            ),
        }
    if type(result) is OracleSubmitResult and name == "adept_oracle_run":
        return {
            "tool": safe_tool_name(name),
            "frozen_content_hash": safe_freeze_seal(result.frozen_content_hash),
            "n_submitted": _safe_count(result.n_submitted),
            "n_failed": _safe_count(result.n_failed),
            "status": "submitted" if _safe_count(result.n_submitted) > 0 else "no_jobs_submitted",
            "provenance": [_record_dict(name, record) for record in result.tool_calls],
            "note": (
                "candidates pre-submitted to the ADEPT MD oracle (non-blocking); poll with "
                "adept_oracle_collect until n_pending==0, then certify_round. No κ is returned."
            ),
        }
    if type(result) is OracleCollectResult and name == "adept_oracle_collect":
        return {
            "tool": safe_tool_name(name),
            "frozen_content_hash": safe_freeze_seal(result.frozen_content_hash),
            "n_total": _safe_count(result.n_total),
            "n_done": _safe_count(result.n_done),
            "n_pending": _safe_count(result.n_pending),
            "n_failed": _safe_count(result.n_failed),
            "provenance": [_record_dict(name, record) for record in result.tool_calls],
            "note": (
                "drain pass over the submitted round; counts only (per-candidate property "
                "values are withheld — blindness). Re-call until n_pending==0, then certify_round."
            ),
        }
    if isinstance(result, ToolCallResult):
        is_ok = result.record.status is ToolCallStatus.OK
        if is_ok and name == "resolve_count":
            return {
                "tool": safe_tool_name(name),
                "n_matched": _safe_count(result.output),
                "provenance": _record_dict(name, result.record),
            }
        return {
            "tool": safe_tool_name(name),
            "status": _safe_enum_value(result.record.status, ToolCallStatus, "failed"),
            "output": _blind_safe_output(name, result.output) if is_ok else None,
            "provenance": _record_dict(name, result.record),
        }
    raise GovernanceMCPError(
        f"cannot serialize a {type(result).__name__} as an MCP tool result "
        "(expected a ToolCallResult, OracleRunResult, OracleSubmitResult, or "
        "OracleCollectResult)."
    )


async def _dispatch_in_thread(
    server: GovernanceMCPServer,
    name: str,
    arguments: dict[str, Any],
    lock: Any | None = None,
) -> Any:
    """Run one tool call in a worker thread, one at a time."""
    import anyio

    if lock is None:
        return await anyio.to_thread.run_sync(server.dispatch, name, arguments)
    async with lock:
        return await anyio.to_thread.run_sync(server.dispatch, name, arguments)


def _wait_until_ready(
    loading: Future[GovernanceMCPServer], timeout_sec: float = 45
) -> GovernanceMCPServer:
    """Wait for the server that is getting ready, but not longer than a client waits for an answer."""
    wait([loading], timeout_sec)
    if not loading.done():
        raise ServerNotReady(
            "The server is still getting ready. The first time, it installs Python packages and "
            "reads the library, which takes a few minutes. Call the tool again in a minute."
        )
    try:
        return loading.result()
    except Exception as exc:
        raise ServerNotReady(f"The server could not get ready: {exc}") from exc


def serve_stdio(
    server: GovernanceMCPServer, loading: Future[GovernanceMCPServer] | None = None
) -> None:  # pragma: no cover
    """Serve the tools over MCP stdio.

    With ``loading``, ``server`` only gives the list of tools, and the loaded server answers the calls.
    """
    try:
        import json

        import anyio
        import mcp.types as types
        from mcp.server.lowlevel import Server
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise GovernanceMCPError(
            "the MCP stdio transport requires the 'mcp' SDK (`pip install mcp`). The "
            "governance core (build_governance_mcp + dispatch) works WITHOUT the SDK "
            "and is what the unit suite exercises."
        ) from exc

    app: Any = Server("polycosci-governance")
    _dispatch_lock = anyio.Lock()

    @app.list_tools()
    async def _list_tools() -> list:
        return [
            types.Tool(
                name=tool.spec.name,
                description=tool.spec.description,
                inputSchema=_input_schema_for(tool.spec.name),
            )
            for tool in server.tools
        ]

    @app.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any] | None) -> list:
        try:
            ready = (
                server
                if loading is None
                else await anyio.to_thread.run_sync(_wait_until_ready, loading)
            )
            result = await _dispatch_in_thread(ready, name, arguments or {}, _dispatch_lock)
            payload = mcp_tool_result(name, result)
        except Exception as exc:  # noqa: BLE001
            payload = _mcp_refusal(name, exc)
        return [types.TextContent(type="text", text=json.dumps(payload))]

    async def _run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await app.run(read_stream, write_stream, app.create_initialization_options())

    anyio.run(_run)
