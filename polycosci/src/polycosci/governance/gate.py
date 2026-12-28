"""Checks the quality and the provenance of a result."""

from __future__ import annotations

from .contracts import (
    CandidateRecord,
    ClaimEligibility,
    ClaimSpec,
    ExecutionProvenanceRecord,
    GateDecision,
    ProvenanceStatus,
    QualityStatus,
    StageArtifact,
    StageName,
    StageStatus,
)


FULL_VERIFIER_STAGES = frozenset({StageName.FULL_VERIFIER, StageName.TC_FULL})


def _find_successful_verifier_stage(
    stage_artifacts: list[StageArtifact],
) -> StageArtifact | None:
    """The first finished measurement stage, or ``None``."""
    for art in stage_artifacts:
        if art.stage in FULL_VERIFIER_STAGES and art.status == StageStatus.SUCCESS:
            return art
    return None


def _provenance_status(
    exec_prov: ExecutionProvenanceRecord | None,
) -> ProvenanceStatus:
    """Provenance status of the run."""
    if exec_prov is None:
        return ProvenanceStatus.MISSING
    return ProvenanceStatus(exec_prov.status.value)


def _quality(
    *,
    verifier: StageArtifact | None,
    prop: str,
    rel_std_max: float,
) -> tuple[QualityStatus, str | None]:
    """Quality status, and the reason if it failed."""
    if verifier is None:
        return QualityStatus.FAIL, "no successful full ADEPT verifier artifact"

    value = verifier.values.get(prop)
    if value is None:
        return (
            QualityStatus.FAIL,
            f"full ADEPT verifier artifact missing primary value '{prop}'",
        )

    rel_std_key = f"{prop}_rel_std"
    rel_std = verifier.value_stats.get(rel_std_key)
    if rel_std is None:
        return (
            QualityStatus.FAIL,
            f"full ADEPT verifier artifact missing dispersion stat '{rel_std_key}'",
        )
    if rel_std > rel_std_max:
        return (
            QualityStatus.FAIL,
            f"{rel_std_key}={rel_std:g} exceeds rel_std_max={rel_std_max:g}",
        )

    return QualityStatus.PASS, None


def _boundary_status(
    *,
    verifier: StageArtifact | None,
    claim_spec: ClaimSpec,
) -> str | None:
    """A note if the value is inside the boundary band."""
    if verifier is None:
        return None
    value = verifier.values.get(claim_spec.property)
    if value is None:
        return None
    low_edge = claim_spec.threshold - claim_spec.boundary_band
    high_edge = claim_spec.threshold + claim_spec.boundary_band
    if low_edge <= value <= high_edge:
        return (
            f"{claim_spec.property}={value:g} within "
            f"±{claim_spec.boundary_band:g} of threshold "
            f"{claim_spec.threshold:g}"
        )
    return None


def evaluate_gate(
    *,
    candidate: CandidateRecord,
    stage_artifacts: list[StageArtifact],
    exec_prov: ExecutionProvenanceRecord | None,
    claim_spec: ClaimSpec,
    rel_std_max: float,
) -> GateDecision:
    """Check the result of one candidate."""
    verifier = _find_successful_verifier_stage(stage_artifacts)
    quality_status, quality_reason = _quality(
        verifier=verifier, prop=claim_spec.property, rel_std_max=rel_std_max
    )
    provenance_status = _provenance_status(exec_prov)
    boundary_status = _boundary_status(verifier=verifier, claim_spec=claim_spec)

    eligible = (
        quality_status == QualityStatus.PASS
        and provenance_status != ProvenanceStatus.MISMATCH
    )
    claim_eligibility = (
        ClaimEligibility.ELIGIBLE if eligible else ClaimEligibility.INELIGIBLE
    )

    return GateDecision(
        candidate_hash=candidate.candidate_hash,
        quality_status=quality_status,
        quality_reason=quality_reason,
        provenance_status=provenance_status,
        boundary_status=boundary_status,
        claim_eligibility=claim_eligibility,
    )
