"""Certifies a finished round and counts the results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .certifier import certify
from .contracts import (
    CandidateRecord,
    CertificateStatus,
    ClaimCertificate,
    ClaimLadder,
    ClaimSpec,
    ExecutionProvenanceRecord,
    HashedArtifact,
    StageArtifact,
    StageName,
    StageStatus,
)
from .gate import evaluate_gate
from .ledger import canonical_hash
from .oracle_stub import STUB_INPUT_SOURCE
from .provenance import verify_candidate_linkage

# Largest relative standard deviation that passes the quality check
DEFAULT_REL_STD_MAX = 0.25


class RoundCertifyError(Exception):
    """The round cannot be certified."""


def _artifacts_are_synthetic(artifacts: Sequence[StageArtifact]) -> bool:
    """True if any result comes from the demo oracle."""
    return any(a.synthetic for a in artifacts)


def certify_one(
    claim_spec: ClaimSpec,
    candidate: CandidateRecord,
    artifacts: list[StageArtifact],
    *,
    rel_std_max: float = DEFAULT_REL_STD_MAX,
    exec_prov: ExecutionProvenanceRecord | None = None,
) -> ClaimCertificate:
    """Certify one candidate."""
    gate = evaluate_gate(
        candidate=candidate,
        stage_artifacts=artifacts,
        exec_prov=exec_prov,
        claim_spec=claim_spec,
        rel_std_max=rel_std_max,
    )
    linkage_errors = verify_candidate_linkage(candidate, artifacts, None, exec_prov, gate)
    if linkage_errors:
        raise RoundCertifyError(
            f"candidate linkage inconsistency for {candidate.candidate_hash!r}: "
            + "; ".join(linkage_errors)
        )
    return certify(
        claim_spec=claim_spec,
        candidate=candidate,
        stage_artifacts=artifacts,
        score_prov=None,
        exec_prov=exec_prov,
        gate=gate,
        input_source=(
            STUB_INPUT_SOURCE if _artifacts_are_synthetic(artifacts) else None
        ),
    )


def synth_infra_stage(candidate: CandidateRecord) -> StageArtifact:
    """A failed stage for a candidate without results."""
    return StageArtifact(
        candidate_hash=candidate.candidate_hash,
        stage=StageName.APG,
        status=StageStatus.FAILED,
        failure_label="infra_oracle_tool_failed: oracle call failed or produced no "
        "artifacts for this frozen candidate",
        artifacts=[
            HashedArtifact(
                name="infra.error",
                hash=canonical_hash([candidate.candidate_hash, "oracle_tool_failed"]),
            )
        ],
    )


@dataclass(frozen=True)
class RoundVerdict:
    """The result of a round: counts and the seal."""

    seal: str
    n_candidates: int
    status_counts: dict[str, int]
    n_infra_failure: int
    rung_index: int = 0
    rung_claim_spec_hash: str = ""
    ladder_hash: str = ""
    n_rungs: int = 1
    # True if the demo oracle was used
    synthetic_oracle: bool = False
    mode: str = ""
    # Targets that this round reached
    rungs_certified: tuple[int, ...] = ()
    ladder_complete: bool = False

    @property
    def certified(self) -> bool:
        """True if the round has at least one hit."""
        return self.status_counts.get(CertificateStatus.HIT.value, 0) > 0


def active_rung(ladder: ClaimLadder, history: Sequence[tuple[int, bool]]) -> int:
    """The active target after the rounds so far."""
    n_rungs = len(ladder.rungs)
    active = 0
    for bound, certified in history:
        if (
            certified
            and isinstance(bound, int)
            and bound == active
            and active < n_rungs - 1
        ):
            active += 1
    return active


def highest_certified_rung(
    ladder: ClaimLadder, history: Sequence[tuple[int, bool]]
) -> int:
    """The highest target reached, or -1."""
    n_rungs = len(ladder.rungs)
    highest = -1
    for bound, certified in history:
        if (
            certified
            and isinstance(bound, int)
            and 0 <= bound < n_rungs
            and bound > highest
        ):
            highest = bound
    return highest


def ladder_complete(
    ladder: ClaimLadder, history: Sequence[tuple[int, bool]]
) -> bool:
    """True if the last target has been reached."""
    n_rungs = len(ladder.rungs)
    return n_rungs > 0 and highest_certified_rung(ladder, history) == n_rungs - 1


def certify_frozen_batch(
    claim_spec: ClaimSpec,
    seal: str,
    members: Sequence[tuple[CandidateRecord, list[StageArtifact]]],
    *,
    rel_std_max: float = DEFAULT_REL_STD_MAX,
    exec_provs: Mapping[str, ExecutionProvenanceRecord] | None = None,
    rung_index: int = 0,
    rung_claim_spec_hash: str = "",
    ladder_hash: str = "",
    n_rungs: int = 1,
    synthetic_oracle: bool = False,
    mode: str = "",
) -> RoundVerdict:
    """Certify all candidates of a round."""
    counts: dict[str, int] = {}
    n_infra = 0
    for candidate, artifacts in members:
        cert = certify_one(
            claim_spec,
            candidate,
            artifacts,
            rel_std_max=rel_std_max,
            exec_prov=(exec_provs or {}).get(candidate.candidate_hash),
        )
        if cert.status is CertificateStatus.INFRA_FAILURE:
            n_infra += 1
        else:
            counts[cert.status.value] = counts.get(cert.status.value, 0) + 1
    return RoundVerdict(
        seal=seal,
        n_candidates=len(members),
        status_counts=counts,
        n_infra_failure=n_infra,
        rung_index=rung_index,
        rung_claim_spec_hash=rung_claim_spec_hash,
        ladder_hash=ladder_hash,
        n_rungs=n_rungs,
        synthetic_oracle=synthetic_oracle,
        mode=mode,
    )


def candidate_statuses(
    claim_spec: ClaimSpec,
    members: Sequence[tuple[CandidateRecord, list[StageArtifact]]],
    *,
    rel_std_max: float = DEFAULT_REL_STD_MAX,
    exec_provs: Mapping[str, ExecutionProvenanceRecord] | None = None,
) -> dict[str, str]:
    """The status of each candidate."""
    statuses: dict[str, str] = {}
    for candidate, artifacts in members:
        cert = certify_one(
            claim_spec,
            candidate,
            artifacts,
            rel_std_max=rel_std_max,
            exec_prov=(exec_provs or {}).get(candidate.candidate_hash),
        )
        statuses[candidate.candidate_hash] = cert.status.value
    return statuses
