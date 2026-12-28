"""Checks which polymers may be used."""

from __future__ import annotations

from enum import Enum
from typing import Mapping

from pydantic import BaseModel, Field

from .arena import Arena
from .contracts import CandidateRecord
from .provenance import canonical_hash
from .resolver import TrainingSet


class EligibilityReason(str, Enum):
    """Why a candidate was rejected."""

    INVALID_RECORD = "invalid_record"
    NO_CANONICAL_IDENTITY = "no_canonical_identity"
    MISSING_SOURCE_PROVENANCE = "missing_source_provenance"
    NO_ARENA = "no_arena"
    MULTIPLE_ARENA = "multiple_arena"
    IN_TRAINING_SET = "in_training_set"
    DUPLICATE = "duplicate"


class CandidateEligibilityDecision(BaseModel):
    """Result for one candidate."""

    candidate_hash: str
    canonical_smiles: str
    source: str
    arena: Arena | None
    accepted: bool
    reason: EligibilityReason | None = None


class CandidateEligibilityReport(BaseModel):
    """Result for the whole library."""

    decisions: list[CandidateEligibilityDecision] = Field(default_factory=list)
    eligible_by_arena: dict[Arena, list[CandidateRecord]] = Field(
        default_factory=dict
    )
    report_hash: str


def _resolve_arena(arenas: set[Arena]) -> tuple[Arena | None, EligibilityReason | None]:
    """Check that a candidate has exactly one arena."""
    if len(arenas) == 1:
        return next(iter(arenas)), None
    if not arenas:
        return None, EligibilityReason.NO_ARENA
    return None, EligibilityReason.MULTIPLE_ARENA


def candidate_eligibility(
    *,
    universe: list[CandidateRecord],
    arena_assignment: Mapping[str, set[Arena]],
    training_set: TrainingSet,
) -> CandidateEligibilityReport:
    """Check every candidate of the library."""
    ordered = sorted(universe, key=lambda c: c.candidate_hash)

    decisions: list[CandidateEligibilityDecision] = []
    eligible_by_arena: dict[Arena, list[CandidateRecord]] = {
        Arena.A: [],
        Arena.B: [],
    }
    admitted_canonicals: set[str] = set()

    for candidate in ordered:
        arena, reason = _decide(
            candidate=candidate,
            arenas=arena_assignment.get(candidate.candidate_hash, set()),
            training_set=training_set,
            admitted_canonicals=admitted_canonicals,
        )
        accepted = reason is None
        if accepted:
            assert arena is not None  # noqa: S101
            admitted_canonicals.add(candidate.canonical_smiles)
            eligible_by_arena[arena].append(candidate)
        decisions.append(
            CandidateEligibilityDecision(
                candidate_hash=candidate.candidate_hash,
                canonical_smiles=candidate.canonical_smiles,
                source=candidate.source,
                arena=arena,
                accepted=accepted,
                reason=reason,
            )
        )

    report_hash = _report_hash(decisions, eligible_by_arena)
    return CandidateEligibilityReport(
        decisions=decisions,
        eligible_by_arena=eligible_by_arena,
        report_hash=report_hash,
    )


def _decide(
    *,
    candidate: CandidateRecord,
    arenas: set[Arena],
    training_set: TrainingSet,
    admitted_canonicals: set[str],
) -> tuple[Arena | None, EligibilityReason | None]:
    """Check one candidate."""
    # 1. The record is complete
    if not (candidate.candidate_id and candidate.smiles and candidate.candidate_hash):
        return None, EligibilityReason.INVALID_RECORD
    # 2. There is a canonical SMILES
    if not candidate.canonical_smiles:
        return None, EligibilityReason.NO_CANONICAL_IDENTITY
    # 3. The source is known
    if not candidate.source:
        return None, EligibilityReason.MISSING_SOURCE_PROVENANCE
    # 4. It has exactly one arena
    arena, arena_reason = _resolve_arena(arenas)
    if arena_reason is not None:
        return None, arena_reason
    # 5. It is not in the training set
    if training_set.contains(candidate.canonical_smiles):
        return arena, EligibilityReason.IN_TRAINING_SET
    # 6. The same polymer was not accepted before
    if candidate.canonical_smiles in admitted_canonicals:
        return arena, EligibilityReason.DUPLICATE
    return arena, None


def _report_hash(
    decisions: list[CandidateEligibilityDecision],
    eligible_by_arena: dict[Arena, list[CandidateRecord]],
) -> str:
    """Hash of the report."""
    payload = {
        "decisions": [
            {
                "candidate_hash": d.candidate_hash,
                "canonical_smiles": d.canonical_smiles,
                "source": d.source,
                "arena": d.arena.value if d.arena is not None else None,
                "accepted": d.accepted,
                "reason": d.reason.value if d.reason is not None else None,
            }
            for d in decisions
        ],
        "eligible": {
            arena.value: [c.candidate_hash for c in records]
            for arena, records in eligible_by_arena.items()
        },
    }
    return canonical_hash(payload)
