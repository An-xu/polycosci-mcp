"""Decides the status of a candidate from its measured values, always with the same rules."""

from __future__ import annotations

from .contracts import (
    CandidateRecord,
    CertificateStatus,
    ClaimSpec,
    ClaimCertificate,
    ExecutionProvenanceRecord,
    ExecutionStatus,
    GateDecision,
    QualityStatus,
    ScoreProvenanceRecord,
    StageArtifact,
    StageName,
    StageStatus,
    ThresholdComparator,
)

# Fidelity name of MD
DECLARED_MD_FIDELITY = "md"

DECLARED_MD_FIDELITY_INDEX = "1"

FULL_VERIFIER_STAGES = frozenset({StageName.FULL_VERIFIER, StageName.TC_FULL})

def _score_is_md(score_prov: ScoreProvenanceRecord) -> bool:
    """True if the score has MD fidelity."""
    if score_prov.fidelity_name is not None:
        return score_prov.fidelity_name.strip().lower() == DECLARED_MD_FIDELITY
    return score_prov.fidelity_index == DECLARED_MD_FIDELITY_INDEX


def _non_md_fidelity_flag(score_prov: ScoreProvenanceRecord) -> str:
    """Note for a score without MD fidelity."""
    if score_prov.fidelity_name is not None:
        return (
            "score-provenance: non-MD fidelity_name "
            f"'{score_prov.fidelity_name}' (declared MD name="
            f"'{DECLARED_MD_FIDELITY}'); GNN score is not claim evidence"
        )
    return (
        "score-provenance: non-MD fidelity_index "
        f"'{score_prov.fidelity_index}' (declared MD index="
        f"'{DECLARED_MD_FIDELITY_INDEX}'); GNN score is not claim evidence"
    )

# Added to every certified claim
SCOPE_CLAUSE = "under ADEPT verifier evidence"

# Claims that are never allowed
STANDARD_DISALLOWED_CLAIMS = (
    "not experimentally validated",
    "scoped to ADEPT verifier evidence",
)

# Sources that count as ADEPT results
ADEPT_VERIFIER_SOURCES = frozenset({"MD", "ADEPT", "MD_ORACLE", "NEMD"})

MD_ORACLE_SOURCES = ADEPT_VERIFIER_SOURCES

# Experimental sources
EXPERIMENTAL_SOURCES = frozenset({"EXP", "EXPERIMENT", "EXPERIMENTAL"})


def _is_md_oracle_source(input_source: str | None) -> bool:
    """True if the source is ADEPT."""
    if input_source is None:
        return True
    return input_source.strip().upper() in ADEPT_VERIFIER_SOURCES


# Stages that build the cell
BUILD_STAGES = (StageName.APG, StageName.OPT)

# Prefix of failures outside the simulation
INFRA_FAILURE_LABEL_PREFIX = "infra_"


def _standard_disallowed() -> list[str]:
    """A new list of the claims that are never allowed."""
    return list(STANDARD_DISALLOWED_CLAIMS)


def _find_failed_build_stage(
    stage_artifacts: list[StageArtifact],
) -> StageArtifact | None:
    """The first failed build stage, or None."""
    for art in stage_artifacts:
        if art.stage in BUILD_STAGES and art.status == StageStatus.FAILED:
            return art
    return None


def _find_infra_failed_stage(
    stage_artifacts: list[StageArtifact],
) -> StageArtifact | None:
    """The first failure outside the simulation, or None."""
    for art in stage_artifacts:
        if art.status == StageStatus.FAILED and (
            art.failure_label or ""
        ).startswith(INFRA_FAILURE_LABEL_PREFIX):
            return art
    return None


def _find_successful_verifier_stage(
    stage_artifacts: list[StageArtifact],
) -> StageArtifact | None:
    """The first finished measurement stage, or None."""
    for art in stage_artifacts:
        if art.stage in FULL_VERIFIER_STAGES and art.status == StageStatus.SUCCESS:
            return art
    return None


def _has_any_success(stage_artifacts: list[StageArtifact]) -> bool:
    return any(a.status == StageStatus.SUCCESS for a in stage_artifacts)


def _threshold_verdict(
    value: float, threshold: float, band: float, comparator: ThresholdComparator
) -> str:
    """Compare a value with a threshold: ``"pass"``, ``"boundary"``, or ``"fail"``."""
    low_edge = threshold - band
    high_edge = threshold + band
    if low_edge <= value <= high_edge:
        return "boundary"
    if comparator is ThresholdComparator.AT_LEAST:
        return "pass" if value > high_edge else "fail"
    # AT_MOST: lower is better
    return "pass" if value < low_edge else "fail"


def certify(
    claim_spec: ClaimSpec,
    candidate: CandidateRecord,
    stage_artifacts: list[StageArtifact],
    score_prov: ScoreProvenanceRecord | None,
    exec_prov: ExecutionProvenanceRecord | None,
    gate: GateDecision,
    *,
    input_source: str | None = None,
) -> ClaimCertificate:
    """Decide the status of one candidate."""
    prop = claim_spec.property
    disallowed = _standard_disallowed()
    audit_flags: list[str] = []

    # Source of the value
    is_synthetic = any(a.synthetic for a in stage_artifacts)
    adept_source = _is_md_oracle_source(input_source)

    if adept_source and not is_synthetic:
        scope = SCOPE_CLAUSE
    else:
        if not adept_source:
            # The source is not ADEPT
            src = input_source.strip() if (input_source and input_source.strip()) else "non-MD"
            scope = f"(input source {src}: non-ADEPT value, NOT certified under ADEPT verifier evidence)"
            audit_flags.append(
                f"NON_MD_INPUT: input_source={src!r} is not an ADEPT verifier source; this "
                "certificate is NOT ADEPT-claim evidence (certifier-mechanics walkthrough)"
            )
            if (
                src.upper() in EXPERIMENTAL_SOURCES
                and not is_synthetic
                and "not experimentally validated" in disallowed
            ):
                # An experimental value is experimentally validated
                disallowed.remove("not experimentally validated")
        else:
            # Demo results are not ADEPT results
            scope = (
                "(synthetic/stub oracle: non-ADEPT demo value, "
                "NOT certified under ADEPT verifier evidence)"
            )
        if is_synthetic:
            audit_flags.append(
                "SYNTHETIC_ORACLE: evidence produced by a synthetic/stub oracle "
                "(demo stand-in); this certificate is NOT ADEPT-claim evidence "
                "regardless of input_source"
            )
        disallowed.append("NOT an ADEPT-derived result")

    # 0. Failure outside the simulation
    infra = _find_infra_failed_stage(stage_artifacts)
    if infra is not None:
        audit_flags.append(
            f"INFRA_FAILURE: failure_label={infra.failure_label!r} — "
            "infrastructure incident (submit/poll/results transport); this "
            "certificate is NOT evidence about the candidate"
        )
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.INFRA_FAILURE,
            claim=(
                "no outcome — infrastructure failure "
                f"({infra.failure_label}); not evidence about the candidate"
            ),
            supporting_artifact_hashes=[a.hash for a in infra.artifacts],
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 1. The cell could not be built
    failed_build = _find_failed_build_stage(stage_artifacts)
    if failed_build is not None:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.VERIFIER_ENVELOPE_FAILURE,
            claim="no claim — candidate failed physical construction",
            supporting_artifact_hashes=[a.hash for a in failed_build.artifacts],
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 2. No finished measurement
    verifier = _find_successful_verifier_stage(stage_artifacts)
    if verifier is None:
        if _has_any_success(stage_artifacts):
            status = CertificateStatus.PROMISING
        else:
            status = CertificateStatus.NOT_ELIGIBLE
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=status,
            claim="not yet claim-eligible (no full ADEPT verifier evidence)",
            supporting_artifact_hashes=[],
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    supporting_hashes = [a.hash for a in verifier.artifacts]

    # 3. Quality check not passed
    if gate.quality_status != QualityStatus.PASS:
        reason = gate.quality_reason or "quality gate failed"
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.NO_CLAIM,
            claim=f"no claim — quality gate failed: {reason}",
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 4. The run did not use the requested settings
    if exec_prov is not None and exec_prov.status == ExecutionStatus.MISMATCH:
        disallowed.append(
            f"{exec_prov.requested_charge_method} produced/caused this result"
        )
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.NO_CLAIM,
            claim=(
                "no claim — execution-provenance mismatch: requested "
                f"{exec_prov.requested_charge_method!r} but the run realized "
                f"{exec_prov.realized_charge_method!r}; the declared action "
                f"cannot be credited {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 5. Note a score without MD fidelity
    if score_prov is not None and not _score_is_md(score_prov):
        audit_flags.append(_non_md_fidelity_flag(score_prov))

    # 6-8. Compare the primary property with its target
    primary_value = verifier.values.get(prop)
    if primary_value is None:
        # No value for the primary property
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.NOT_ELIGIBLE,
            claim=(
                f"not claim-eligible — full ADEPT verifier stage missing "
                f"'{prop}' value {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    low_edge = claim_spec.threshold - claim_spec.boundary_band
    high_edge = claim_spec.threshold + claim_spec.boundary_band

    # 6. Below the band
    if primary_value < low_edge:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.MD_NEGATIVE,
            claim=(
                f"MD-negative: {prop}={primary_value:g} {claim_spec.unit} "
                f"below threshold {claim_spec.threshold:g} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 7. Inside the band
    if primary_value <= high_edge:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.BOUNDARY,
            claim=(
                f"boundary: {prop}={primary_value:g} {claim_spec.unit} within "
                f"±{claim_spec.boundary_band:g} of threshold "
                f"{claim_spec.threshold:g} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 8a. Additional thresholds
    add_fail: list[str] = []
    add_missing: list[str] = []
    add_boundary: list[str] = []
    for t in claim_spec.additional_thresholds:
        tv = verifier.values.get(t.property)
        if tv is None:
            add_missing.append(t.property)
            continue
        verdict = _threshold_verdict(tv, t.threshold, t.boundary_band, t.comparator)
        if verdict == "fail":
            add_fail.append(
                f"{t.property}={tv:g} {t.unit} fails {t.comparator.value} {t.threshold:g}"
            )
        elif verdict == "boundary":
            add_boundary.append(
                f"{t.property}={tv:g} {t.unit} within ±{t.boundary_band:g} of {t.threshold:g}"
            )

    if add_fail:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.MD_NEGATIVE,
            claim=(
                f"MD-negative (multi-threshold): {prop}={primary_value:g} "
                f"{claim_spec.unit} meets the primary but the conjunctive claim "
                f"fails — {'; '.join(sorted(add_fail))} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    if add_missing:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.NOT_ELIGIBLE,
            claim=(
                f"high-{prop} ({prop}={primary_value:g} {claim_spec.unit}) but not "
                f"claim-eligible — missing additional-threshold evidence for "
                f"{', '.join(sorted(add_missing))} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    if add_boundary:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.BOUNDARY,
            claim=(
                f"boundary (multi-threshold): {prop}={primary_value:g} "
                f"{claim_spec.unit} meets the primary but an additional threshold "
                f"is within band — {'; '.join(sorted(add_boundary))} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # 8. Above the band: check the constraint windows
    missing: list[str] = []
    out_of_window: list[str] = []
    for window in claim_spec.constraints:
        value = verifier.values.get(window.property)
        if value is None:
            missing.append(window.property)
        elif not window.contains(value):
            out_of_window.append(window.property)

    if missing:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.NOT_ELIGIBLE,
            claim=(
                f"high-{prop} ({prop}={primary_value:g} {claim_spec.unit}) but not "
                f"claim-eligible — missing constraint evidence for "
                f"{', '.join(missing)} {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    if out_of_window:
        return ClaimCertificate(
            candidate_id=candidate.candidate_id,
            claim_spec_property=prop,
            status=CertificateStatus.HIT_OUT_OF_WINDOW,
            claim=(
                f"high-{prop} ({prop}={primary_value:g} {claim_spec.unit}) but outside "
                f"{', '.join(out_of_window)} window {scope}"
            ),
            supporting_artifact_hashes=supporting_hashes,
            provenance_status=_provenance_status_str(exec_prov),
            quality_status=gate.quality_status.value,
            disallowed_claims=disallowed,
            audit_flags=audit_flags,
        )

    # Every constraint is met
    return ClaimCertificate(
        candidate_id=candidate.candidate_id,
        claim_spec_property=prop,
        status=CertificateStatus.HIT,
        claim=(
            f"usable hit: {prop}={primary_value:g} {claim_spec.unit} "
            f">= threshold {claim_spec.threshold:g} and within all constraint "
            f"windows {scope}"
        ),
        supporting_artifact_hashes=supporting_hashes,
        provenance_status=_provenance_status_str(exec_prov),
        quality_status=gate.quality_status.value,
        disallowed_claims=disallowed,
        audit_flags=audit_flags,
    )


def _provenance_status_str(exec_prov: ExecutionProvenanceRecord | None) -> str:
    """The run status as text."""
    if exec_prov is None:
        return ExecutionStatus.MISSING.value
    return exec_prov.status.value
