"""Finds the library polymers that match a search card."""

from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable

from .admission import (
    APG_UNSUPPORTED_SMARTS,
    StructureMatcher,
    TypingDryRun,
    TypingDryRunResult,
    check_apg_admission,
    matches_any_smarts,
)
from .contracts import CandidateRecord, SearchProgramCard

__all__ = [
    "APG_UNSUPPORTED_SMARTS",
    "StructureMatcher",
    "Surrogate",
    "TrainingSet",
    "TypingDryRun",
    "TypingDryRunResult",
    "resolve",
]


# ---------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------


@runtime_checkable
class Surrogate(Protocol):
    """The GNN."""

    def uncertainty(self, smiles: str) -> float: ...

    def predict(self, smiles: str) -> dict[str, float]: ...


@runtime_checkable
class TrainingSet(Protocol):
    """The polymers of the training set."""

    def contains(self, canonical_smiles: str) -> bool: ...


# ---------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------


def _matches_all_substructures(
    smiles: str,
    substructure_smarts: list[str],
    matcher: StructureMatcher,
) -> bool:
    """True if every pattern matches."""
    return all(matcher.matches(smiles, smarts) for smarts in substructure_smarts)


def _passes_uncertainty_floor(
    smiles: str,
    gnn_uncertainty_min: float | None,
    surrogate: Surrogate | None,
) -> bool:
    """True if the model uncertainty is high enough."""
    if gnn_uncertainty_min is None:
        return True
    if surrogate is None:
        return False
    return surrogate.uncertainty(smiles) >= gnn_uncertainty_min


def _passes_label_exclusion(
    canonical_smiles: str,
    exclude_labeled: bool,
    training_set: TrainingSet,
) -> bool:
    """False for a training-set polymer when these are excluded."""
    if not exclude_labeled:
        return True
    return not training_set.contains(canonical_smiles)


def _passes_substructure_exclusion(
    smiles: str,
    exclude_smarts: tuple[str, ...],
    matcher: StructureMatcher,
) -> bool:
    """True if no excluded pattern matches."""
    return not matches_any_smarts(smiles, exclude_smarts, matcher)


def resolve(
    *,
    card: SearchProgramCard,
    universe: Iterable[CandidateRecord],
    matcher: StructureMatcher,
    surrogate: Surrogate | None,
    training_set: TrainingSet,
    extra_exclude_smarts: tuple[str, ...] = APG_UNSUPPORTED_SMARTS,
    typing_preflight: TypingDryRun | None = None,
) -> list[CandidateRecord]:
    """Return the polymers that match the card."""
    criterion = card.selection_criterion
    exclude_smarts = (*extra_exclude_smarts, *criterion.exclude_smarts)

    # Check that the SMARTS can be read
    validate_smarts = getattr(matcher, "validate_smarts", None)
    if validate_smarts is not None:
        for smarts in (*criterion.substructure_smarts, *exclude_smarts):
            validate_smarts(smarts)

    selected: list[CandidateRecord] = []
    seen_hashes: set[str] = set()

    for candidate in universe:
        if candidate.candidate_hash in seen_hashes:
            continue
        if not _matches_all_substructures(
            candidate.smiles, criterion.substructure_smarts, matcher
        ):
            continue
        # Leave out the excluded patterns
        if not _passes_substructure_exclusion(
            candidate.canonical_smiles, tuple(criterion.exclude_smarts), matcher
        ):
            continue
        # Leave out polymers that cannot be built
        if not check_apg_admission(
            candidate,
            matcher=matcher,
            typing_preflight=typing_preflight,
            unsupported_smarts=extra_exclude_smarts,
        ).admissible:
            continue
        if not _passes_uncertainty_floor(
            candidate.smiles, criterion.gnn_uncertainty_min, surrogate
        ):
            continue
        if not _passes_label_exclusion(
            candidate.canonical_smiles, criterion.exclude_labeled, training_set
        ):
            continue
        seen_hashes.add(candidate.candidate_hash)
        selected.append(candidate)

    return selected
