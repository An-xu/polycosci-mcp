"""Records how scores and MD runs were made."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .certifier import _non_md_fidelity_flag, _score_is_md
from .contracts import (
    CandidateRecord,
    ExecutionProvenanceRecord,
    ExecutionStatus,
    GateDecision,
    ScoreProvenanceRecord,
    StageArtifact,
)

__all__ = [
    "canonical_hash",
    "record_score_provenance",
    "assert_md_fidelity",
    "record_execution_provenance",
    "verify_candidate_linkage",
]


def canonical_hash(obj: Any) -> str:
    """sha256 hash of an object written as sorted JSON."""
    encoded = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def record_score_provenance(
    *,
    candidate_hash: str,
    model_ckpt_hash: str,
    scaler_hash: str,
    featurizer: str,
    training_split: str,
    pool_version: str,
    fidelity_index: str,
    fidelity_name: str | None = None,
    prediction: dict,
    timestamp: str | None = None,
) -> ScoreProvenanceRecord:
    """Record a GNN score."""
    return ScoreProvenanceRecord(
        candidate_hash=candidate_hash,
        model_ckpt_hash=model_ckpt_hash,
        scaler_hash=scaler_hash,
        featurizer=featurizer,
        training_split=training_split,
        pool_version=pool_version,
        fidelity_index=fidelity_index,
        fidelity_name=fidelity_name,
        prediction=prediction,
        pred_hash=canonical_hash(prediction),
        timestamp=timestamp,
    )


def assert_md_fidelity(record: ScoreProvenanceRecord) -> list[str]:
    """Return a note if the score has no MD fidelity."""
    if not _score_is_md(record):
        return [_non_md_fidelity_flag(record)]
    return []


def record_execution_provenance(
    *,
    candidate_hash: str,
    run_id: str,
    requested_charge_method: str,
    realized_charge_method: str | None,
    force_field_version: str,
    lammps_version: str,
    apg_version: str,
    seed: int,
    raw_log_hash: str,
    parsed_output_hash: str,
) -> ExecutionProvenanceRecord:
    """Record an MD run."""
    if not realized_charge_method:
        status = ExecutionStatus.MISSING
        realized = ""
    elif requested_charge_method != realized_charge_method:
        status = ExecutionStatus.MISMATCH
        realized = realized_charge_method
    else:
        status = ExecutionStatus.CONSISTENT
        realized = realized_charge_method

    return ExecutionProvenanceRecord(
        candidate_hash=candidate_hash,
        run_id=run_id,
        requested_charge_method=requested_charge_method,
        realized_charge_method=realized,
        force_field_version=force_field_version,
        lammps_version=lammps_version,
        apg_version=apg_version,
        seed=seed,
        raw_log_hash=raw_log_hash,
        parsed_output_hash=parsed_output_hash,
        status=status,
    )


def verify_candidate_linkage(
    candidate: CandidateRecord,
    stage_artifacts: list[StageArtifact],
    score_prov: ScoreProvenanceRecord | None,
    exec_prov: ExecutionProvenanceRecord | None,
    gate: GateDecision,
) -> list[str]:
    """Check that every record belongs to this candidate."""
    expected = candidate.candidate_hash
    errors: list[str] = []

    for i, art in enumerate(stage_artifacts):
        if art.candidate_hash != expected:
            errors.append(
                f"stage_artifacts[{i}] ({art.stage.value}) candidate_hash "
                f"'{art.candidate_hash}' != candidate '{expected}'"
            )

    if score_prov is not None and score_prov.candidate_hash != expected:
        errors.append(
            f"score_prov candidate_hash '{score_prov.candidate_hash}' "
            f"!= candidate '{expected}'"
        )

    if exec_prov is not None and exec_prov.candidate_hash != expected:
        errors.append(
            f"exec_prov candidate_hash '{exec_prov.candidate_hash}' "
            f"!= candidate '{expected}'"
        )

    if gate.candidate_hash != expected:
        errors.append(
            f"gate candidate_hash '{gate.candidate_hash}' "
            f"!= candidate '{expected}'"
        )

    return errors
