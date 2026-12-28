"""Checks whether a candidate can be built and run in ADEPT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, runtime_checkable

from .contracts import CandidateRecord


# ---------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------


@runtime_checkable
class StructureMatcher(Protocol):
    """Finds a SMARTS pattern in a SMILES."""

    def matches(self, smiles: str, smarts: str) -> bool: ...


@dataclass(frozen=True)
class TypingDryRunResult:
    """Result of the atom-typing check."""

    ok: bool
    reason: str = ""


@runtime_checkable
class TypingDryRun(Protocol):
    """Tests whether ADEPT can assign atom types."""

    def check(self, candidate: CandidateRecord) -> TypingDryRunResult: ...


# ---------------------------------------------------------------------
# Motifs that ADEPT cannot build
# ---------------------------------------------------------------------

APG_UNSUPPORTED_SMARTS: tuple[str, ...] = ("[nH]",)


# ---------------------------------------------------------------------
# Result and check
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionVerdict:
    """Whether a candidate can be built, and why not."""

    admissible: bool
    reason: str | None = None


def matches_any_smarts(
    smiles: str, smarts_patterns: Iterable[str], matcher: StructureMatcher
) -> bool:
    """True if the SMILES contains any of the patterns."""
    return any(matcher.matches(smiles, smarts) for smarts in smarts_patterns)


def check_apg_admission(
    candidate: CandidateRecord,
    *,
    matcher: StructureMatcher,
    typing_preflight: TypingDryRun | None = None,
    unsupported_smarts: tuple[str, ...] = APG_UNSUPPORTED_SMARTS,
) -> AdmissionVerdict:
    """Check one candidate for MD."""
    for smarts in unsupported_smarts:
        if matcher.matches(candidate.canonical_smiles, smarts):
            return AdmissionVerdict(
                admissible=False, reason=f"apg_unsupported_smarts:{smarts}"
            )
    if typing_preflight is not None:
        preflight = typing_preflight.check(candidate)
        if not preflight.ok:
            return AdmissionVerdict(
                admissible=False,
                reason=f"apg_typing_dry_run_failed:{preflight.reason}",
            )
    return AdmissionVerdict(admissible=True, reason=None)


def admission_refusals(
    candidates: Iterable[CandidateRecord],
    *,
    matcher: StructureMatcher,
    typing_preflight: TypingDryRun | None = None,
    unsupported_smarts: tuple[str, ...] = APG_UNSUPPORTED_SMARTS,
) -> list[tuple[CandidateRecord, AdmissionVerdict]]:
    """The candidates that cannot be built, with the reason."""
    refusals: list[tuple[CandidateRecord, AdmissionVerdict]] = []
    for candidate in candidates:
        verdict = check_apg_admission(
            candidate,
            matcher=matcher,
            typing_preflight=typing_preflight,
            unsupported_smarts=unsupported_smarts,
        )
        if not verdict.admissible:
            refusals.append((candidate, verdict))
    return refusals


# ---------------------------------------------------------------------
# Check for DFT
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class EmbedDryRunResult:
    """Result of the 3D-structure check."""

    ok: bool
    reason: str = ""


@runtime_checkable
class EmbedDryRun(Protocol):
    """Tests whether RDKit can make a 3D structure."""

    def check(self, candidate: CandidateRecord) -> EmbedDryRunResult: ...


def check_dft_admission(
    candidate: CandidateRecord,
    *,
    embed_preflight: EmbedDryRun | None = None,
) -> AdmissionVerdict:
    """Check one candidate for DFT."""
    if embed_preflight is not None:
        result = embed_preflight.check(candidate)
        if not result.ok:
            return AdmissionVerdict(
                admissible=False, reason=f"dft_embed_failed:{result.reason}"
            )
    return AdmissionVerdict(admissible=True, reason=None)


# ---------------------------------------------------------------------
# Check by property
# ---------------------------------------------------------------------


def check_admission(
    candidate: CandidateRecord,
    *,
    run_apg: bool,
    run_dft: bool,
    matcher: StructureMatcher,
    typing_preflight: TypingDryRun | None = None,
    embed_preflight: EmbedDryRun | None = None,
    unsupported_smarts: tuple[str, ...] = APG_UNSUPPORTED_SMARTS,
) -> AdmissionVerdict:
    """Check one candidate for the stages that will run."""
    reasons: list[str] = []
    if run_apg:
        verdict = check_apg_admission(
            candidate,
            matcher=matcher,
            typing_preflight=typing_preflight,
            unsupported_smarts=unsupported_smarts,
        )
        if not verdict.admissible and verdict.reason is not None:
            reasons.append(verdict.reason)
    if run_dft:
        verdict = check_dft_admission(candidate, embed_preflight=embed_preflight)
        if not verdict.admissible and verdict.reason is not None:
            reasons.append(verdict.reason)
    if reasons:
        return AdmissionVerdict(admissible=False, reason="; ".join(reasons))
    return AdmissionVerdict(admissible=True, reason=None)
