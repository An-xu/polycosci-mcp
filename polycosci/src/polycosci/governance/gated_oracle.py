"""Oracles that check the permission to run MD before every submission."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

from .contracts import (
    CandidateRecord,
    ClaimLadder,
    ClaimSpec,
    ExecutionProvenanceRecord,
    HashedArtifact,
    StageArtifact,
    StageName,
    StageStatus,
)
from .freeze import FreezeArtifact
from .grant_budget import GrantBudgetLedger
from .ledger import canonical_hash, claim_spec_canonical_hash, ladder_canonical_hash
from .loop_grant import (
    LoopGrant,
    LoopGrantVerificationError,
    assert_loop_grant_active,
    eligible_set_hash,
    verify_loop_grant,
)
from .md_submission_gate import ApprovalRecord, Authorization, authorize_md_run

__all__ = [
    "GatedADEPTOracle",
    "GrantGatedADEPTOracle",
    "GATE_DENIED_LABEL",
    "GRANT_DENIED_LABEL",
    "SubmitOutcome",
]


@dataclass(frozen=True)
class SubmitOutcome:
    """Whether one candidate was submitted."""

    candidate_hash: str
    submitted: bool

# Failure label of a candidate that the check refused
GATE_DENIED_LABEL = "infra_md_not_submitted_gate_denied"


class GatedADEPTOracle:
    """Checks the freeze and the approval before every submission."""

    def __init__(
        self,
        *,
        inner: object,
        freeze_artifact: FreezeArtifact | None = None,
        expected_hash: str | None = None,
        approval: ApprovalRecord | None = None,
        budget_cap: int = 0,
    ) -> None:
        # The budget must be a plain integer
        if isinstance(budget_cap, bool) or not isinstance(budget_cap, int):
            raise TypeError(
                "budget_cap must be a non-bool int, got "
                f"{type(budget_cap).__name__} {budget_cap!r}"
            )
        self._inner = inner
        self._freeze_artifact = freeze_artifact
        self._expected_hash = expected_hash
        self._approval = approval
        self._budget_cap = budget_cap
        self._budget_used = 0
        # Hashes of the sealed candidates
        self._frozen_hashes: frozenset[str] = frozenset(
            h
            for arm in (freeze_artifact.arms if freeze_artifact is not None else [])
            for h in arm.candidate_hashes
        )

    @property
    def budget_used(self) -> int:
        """Number of submissions so far."""
        return self._budget_used

    @property
    def budget_cap(self) -> int:
        return self._budget_cap

    @property
    def inner(self) -> object:
        """The oracle behind the check."""
        return self._inner

    def authorize(self, *, n_requested: int = 1) -> Authorization:
        """Check whether a submission is allowed, without using the budget."""
        return authorize_md_run(
            freeze_artifact=self._freeze_artifact,
            expected_hash=self._expected_hash,
            approval=self._approval,
            budget_used=self._budget_used,
            budget_cap=self._budget_cap,
            n_requested=n_requested,
        )

    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]:
        """Submit the candidate if the check allows it, else return a "not submitted" stage."""
        inner = self._inner
        auth = type(self).authorize(self, n_requested=1)
        if not auth.authorized:
            return [type(self)._not_submitted(candidate.candidate_hash, auth.reason)]
        # Only sealed candidates may be submitted
        if candidate.candidate_hash not in self._frozen_hashes:
            return [
                type(self)._not_submitted(
                    candidate.candidate_hash,
                    f"candidate {candidate.candidate_hash} is NOT in the frozen set "
                    "(post-hoc selection blocked)",
                )
            ]
        # Count the submission
        self._budget_used += 1
        return inner.run(candidate=candidate, claim_spec=claim_spec)

    @staticmethod
    def _not_submitted(candidate_hash: str, reason: str) -> StageArtifact:
        """Stage result of a candidate that was not submitted."""
        return StageArtifact(
            candidate_hash=candidate_hash,
            stage=StageName.APG,
            status=StageStatus.FAILED,
            failure_label=f"{GATE_DENIED_LABEL}: {reason}",
            artifacts=[
                HashedArtifact(
                    name="gate.denied",
                    hash=canonical_hash(
                        {"candidate": candidate_hash, "reason": reason}
                    ),
                )
            ],
        )


# Failure label of a candidate that the grant refused
GRANT_DENIED_LABEL = "infra_md_not_submitted_grant_denied"


class GrantGatedADEPTOracle:
    """Checks a ``LoopGrant`` before every submission."""

    def __init__(
        self,
        *,
        inner: object,
        grant: LoopGrant | None = None,
        eligible_candidate_hashes: Iterable[str] = (),
        expected_grant_hash: str | None = None,
        budget_used: int = 0,
        budget_ledger: object | None = None,
        claim_ladder: ClaimLadder | None = None,
    ) -> None:
        if isinstance(budget_used, bool) or not isinstance(budget_used, int) or budget_used < 0:
            raise TypeError(
                "budget_used must be a non-bool int >= 0, got "
                f"{type(budget_used).__name__} {budget_used!r}"
            )
        self._inner = inner
        self._grant = grant
        # The targets that the grant allows
        if claim_ladder is not None and type(claim_ladder) is not ClaimLadder:
            raise TypeError(
                f"claim_ladder must be an exact ClaimLadder, got {type(claim_ladder).__name__}"
            )
        self._claim_ladder: ClaimLadder | None = (
            ClaimLadder.model_validate(
                json.loads(ClaimLadder.model_dump_json(claim_ladder))
            )
            if claim_ladder is not None
            else None
        )
        # Hashes of the candidates that may be submitted
        self._eligible: frozenset[str] = frozenset(str(h) for h in eligible_candidate_hashes)
        self._expected_grant_hash = expected_grant_hash
        self._budget_used = budget_used
        # Candidates that were already checked
        self._gate_authorized: set[str] = set()
        self._gate_denied: dict[str, str] = {}
        # Ledger that keeps the used budget after a restart
        self._budget_ledger = budget_ledger

    @property
    def budget_used(self) -> int:
        """Number of submissions so far."""
        return self._budget_used

    @property
    def budget_cap(self) -> int:
        """Largest number of MD jobs under the grant (0 without a grant)."""
        grant = self._canonical_grant()
        return grant.budget_cap if grant is not None else 0

    def budget_snapshot(self) -> tuple[int, int]:
        """``(used, cap)`` of the MD jobs."""
        grant = self._canonical_grant()
        cap = grant.budget_cap if grant is not None else 0
        if type(self._budget_ledger) is GrantBudgetLedger and grant is not None:
            try:
                used = GrantBudgetLedger.count(self._budget_ledger, grant.grant_content_hash)
            except Exception:  # noqa: BLE001
                used = self._budget_used
        else:
            used = self._budget_used
        return int(used), int(cap)

    @property
    def inner(self) -> object:
        """The oracle behind the check."""
        return self._inner

    def execution_provenance(
        self, candidate_hash: str
    ) -> ExecutionProvenanceRecord | None:
        """How the candidate was really run, from the inner oracle."""
        probe = getattr(self._inner, "execution_provenance", None)
        if not callable(probe):
            return None
        try:
            record = probe(str(candidate_hash))
        except Exception:  # noqa: BLE001
            return None
        return record if isinstance(record, ExecutionProvenanceRecord) else None

    def _canonical_grant(self) -> LoopGrant | None:
        """The grant as plain values, or None when it is not valid."""
        grant = self._grant
        if grant is None or type(grant) is not LoopGrant:
            return None
        try:
            return LoopGrant.model_validate(json.loads(LoopGrant.model_dump_json(grant)))
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _canonical_candidate(candidate: CandidateRecord) -> CandidateRecord | None:
        """The candidate as plain values, or None when it is not valid."""
        if type(candidate) is not CandidateRecord:
            return None
        try:
            return CandidateRecord.model_validate(json.loads(CandidateRecord.model_dump_json(candidate)))
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _canonical_claim_spec(claim_spec: ClaimSpec) -> ClaimSpec | None:
        """The claim as plain values, or None when it is not valid."""
        if type(claim_spec) is not ClaimSpec:
            return None
        try:
            return ClaimSpec.model_validate(json.loads(ClaimSpec.model_dump_json(claim_spec)))
        except Exception:  # noqa: BLE001
            return None

    def authorize(self, *, n_requested: int = 1, grant: LoopGrant | None = None) -> tuple[bool, str]:
        """Check the grant itself: hash, expiry date, approval, candidate set, and budget."""
        if grant is None:
            if self._grant is None:
                return False, "no LoopGrant supplied, so no real MD can run"
            if type(self._grant) is not LoopGrant:
                return False, f"grant is not an exact LoopGrant (got {type(self._grant).__name__}) — refusing"
            grant = self._canonical_grant()
        if grant is None:
            return False, "grant failed canonicalization (un-serializable value-object) — refusing"
        try:
            verify_loop_grant(grant, expected_hash=self._expected_grant_hash)
        except LoopGrantVerificationError as exc:
            return False, f"loop grant did not verify: {exc}"
        except Exception as exc:  # noqa: BLE001
            return False, f"loop grant verification errored: {type(exc).__name__}"
        # The grant must not have expired
        from datetime import datetime, timezone

        try:
            assert_loop_grant_active(
                grant,
                now_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                require_expiry=False,
            )
        except LoopGrantVerificationError as exc:
            return False, f"loop grant not active: {exc}"
        if grant.approved is not True:
            return False, (
                f"grant.approved is not True (approver {grant.approver!r} reviewed and did NOT authorize)"
            )
        if eligible_set_hash(self._eligible) != grant.eligible_candidate_set_hash:
            return False, (
                "runtime eligible set does not hash to the grant's committed "
                "eligible_candidate_set_hash (set widened/edited after signing) — refusing"
            )
        # Jobs used so far
        used = (
            GrantBudgetLedger.count(self._budget_ledger, grant.grant_content_hash)
            if type(self._budget_ledger) is GrantBudgetLedger
            else self._budget_used
        )
        if used + n_requested > grant.budget_cap:
            return False, (
                f"budget exhausted: {used} used + {n_requested} > cap {grant.budget_cap}"
            )
        return True, "AUTHORIZED by loop grant"

    def _claim_spec_matches(self, claim_spec: ClaimSpec, *, grant: LoopGrant | None = None) -> tuple[bool, str]:
        """True if the grant allows this claim."""
        if grant is None:
            grant = self._canonical_grant()
        if grant is None:
            return False, "grant unavailable for claim_spec binding — refusing"
        if type(claim_spec) is not ClaimSpec:
            return False, f"claim_spec is not an exact ClaimSpec (got {type(claim_spec).__name__}) — refusing"
        try:
            canonical_cs = ClaimSpec.model_validate(json.loads(ClaimSpec.model_dump_json(claim_spec)))
            runtime_hash = claim_spec_canonical_hash(canonical_cs)
        except Exception as exc:  # noqa: BLE001
            return False, f"claim_spec failed canonicalization: {type(exc).__name__}"
        # With a ladder of targets, any of its targets is allowed
        ladder_hash = getattr(grant, "claim_ladder_hash", None)
        if ladder_hash:
            if self._claim_ladder is None:
                return False, (
                    "the grant binds a claim_ladder_hash but this gate holds no "
                    "claim_ladder — refusing"
                )
            try:
                if ladder_canonical_hash(self._claim_ladder) != ladder_hash:
                    return False, (
                        "the gate's claim_ladder does not match the grant's signed "
                        "claim_ladder_hash — refusing"
                    )
                rung_hashes = {
                    claim_spec_canonical_hash(r) for r in self._claim_ladder.rungs
                }
            except Exception as exc:  # noqa: BLE001
                return False, f"claim_ladder failed canonicalization: {type(exc).__name__}"
            if runtime_hash not in rung_hashes:
                return False, (
                    "runtime claim_spec is not a rung of the granted claim ladder — refusing"
                )
            return True, "claim_spec is a rung of the granted ladder"
        if runtime_hash != grant.claim_spec_hash:
            return False, "runtime claim_spec does not match the grant's signed claim_spec_hash — refusing"
        return True, "claim_spec matches the grant"

    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]:
        """Submit the candidate if the grant allows it, else return a "not submitted" stage."""
        inner = self._inner
        ledger = self._budget_ledger
        grant = self._canonical_grant()
        canonical = type(self)._canonical_candidate(candidate)
        if canonical is None:
            return [type(self)._not_submitted(
                "unknown", "candidate failed canonicalization (not an exact CandidateRecord) — refusing"
            )]
        candidate = canonical
        canonical_cs = type(self)._canonical_claim_spec(claim_spec)
        if canonical_cs is None:
            return [type(self)._not_submitted(
                candidate.candidate_hash, "claim_spec failed canonicalization (not an exact ClaimSpec) — refusing"
            )]
        claim_spec = canonical_cs
        # An oracle that runs real MD needs a budget ledger
        from .oracle_stub import StubOracle

        clean_stub = type(inner) is StubOracle and "run" not in inner.__dict__
        if not clean_stub and type(ledger) is not GrantBudgetLedger:
            return [
                type(self)._not_submitted(
                    candidate.candidate_hash,
                    "real-MD submit refused: no persistent GrantBudgetLedger wired for a real oracle "
                    "(the per-process budget resets on relaunch)",
                )
            ]
        # Check the grant, the claim, and the candidate
        _already_charged = (
            type(ledger) is GrantBudgetLedger
            and grant is not None
            and GrantBudgetLedger.is_charged(
                ledger, grant.grant_content_hash, candidate.candidate_hash
            )
        )
        ok, reason = type(self).authorize(
            self, n_requested=0 if _already_charged else 1, grant=grant
        )
        if not ok:
            return [type(self)._not_submitted(candidate.candidate_hash, reason)]
        cs_ok, cs_reason = type(self)._claim_spec_matches(self, claim_spec, grant=grant)
        if not cs_ok:
            return [type(self)._not_submitted(candidate.candidate_hash, cs_reason)]
        chash = candidate.candidate_hash
        if chash not in self._eligible:
            return [
                type(self)._not_submitted(
                    candidate.candidate_hash,
                    f"candidate {chash} is NOT in the grant's eligible set "
                    "(out-of-universe / post-hoc selection blocked)",
                )
            ]
        # Take one job from the budget
        if type(ledger) is GrantBudgetLedger:
            if grant is None or not GrantBudgetLedger.try_reserve(
                ledger, grant.grant_content_hash, grant.budget_cap, candidate_hash=chash
            ):
                return [
                    type(self)._not_submitted(
                        candidate.candidate_hash,
                        "budget exhausted: this grant's persistent MD-job cap was already reached "
                        "(global across all processes / relaunches) — refusing to submit",
                    )
                ]
        else:
            self._budget_used += 1
        if clean_stub:
            return StubOracle.run(inner, candidate=candidate, claim_spec=claim_spec)
        return inner.run(candidate=candidate, claim_spec=claim_spec)

    # ---------------------------------------------------------------------
    # Submit and collect separately
    # ---------------------------------------------------------------------
    def _authorize_charge_once(
        self, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> tuple[object | None, CandidateRecord, ClaimSpec, str]:
        """Check one candidate against the grant and count it once in the budget."""
        inner = self._inner
        ledger = self._budget_ledger
        grant = self._canonical_grant()
        canonical = type(self)._canonical_candidate(candidate)
        if canonical is None:
            return None, candidate, claim_spec, (
                "candidate failed canonicalization (not an exact CandidateRecord) — refusing"
            )
        candidate = canonical
        canonical_cs = type(self)._canonical_claim_spec(claim_spec)
        if canonical_cs is None:
            return None, candidate, claim_spec, (
                "claim_spec failed canonicalization (not an exact ClaimSpec) — refusing"
            )
        claim_spec = canonical_cs
        chash = candidate.candidate_hash

        from .oracle_stub import StubOracle

        clean_stub = type(inner) is StubOracle and "run" not in inner.__dict__

        # The candidate was already checked
        if chash in self._gate_authorized:
            return inner, candidate, claim_spec, "already authorized (no re-charge)"
        if chash in self._gate_denied:
            return None, candidate, claim_spec, self._gate_denied[chash]

        def _deny(reason: str) -> tuple[None, CandidateRecord, ClaimSpec, str]:
            self._gate_denied[chash] = reason
            return None, candidate, claim_spec, reason

        if not clean_stub and type(ledger) is not GrantBudgetLedger:
            return _deny(
                "real-MD submit refused: no persistent GrantBudgetLedger wired for a real oracle "
                "(the per-process budget resets on relaunch)"
            )
        already_charged = (
            type(ledger) is GrantBudgetLedger
            and grant is not None
            and GrantBudgetLedger.is_charged(ledger, grant.grant_content_hash, chash)
        )
        ok, reason = type(self).authorize(
            self, n_requested=0 if already_charged else 1, grant=grant
        )
        if not ok:
            return _deny(reason)
        cs_ok, cs_reason = type(self)._claim_spec_matches(self, claim_spec, grant=grant)
        if not cs_ok:
            return _deny(cs_reason)
        if chash not in self._eligible:
            return _deny(
                f"candidate {chash} is NOT in the grant's eligible set "
                "(out-of-universe / post-hoc selection blocked)"
            )
        # Take one job from the budget
        if type(ledger) is GrantBudgetLedger:
            if grant is None or not GrantBudgetLedger.try_reserve(
                ledger, grant.grant_content_hash, grant.budget_cap, candidate_hash=chash
            ):
                return _deny(
                    "budget exhausted: this grant's persistent MD-job cap was already reached "
                    "(global across all processes / relaunches) — refusing to submit"
                )
        else:
            self._budget_used += 1
        self._gate_authorized.add(chash)
        return inner, candidate, claim_spec, "AUTHORIZED by loop grant"

    def submit_all(
        self, *, candidates: Iterable[CandidateRecord], claim_spec: ClaimSpec
    ) -> list[SubmitOutcome]:
        """Submit every allowed candidate so that the jobs run at the same time."""
        outcomes: list[SubmitOutcome] = []
        for candidate in candidates:
            raw = getattr(candidate, "candidate_hash", None)
            chash = raw if isinstance(raw, str) else "unknown"
            confirmed = False
            try:
                inner, canonical, canonical_cs, _reason = self._authorize_charge_once(
                    candidate, claim_spec
                )
                if isinstance(getattr(canonical, "candidate_hash", None), str):
                    chash = canonical.candidate_hash
                if inner is not None:
                    inner_submit_all = getattr(inner, "submit_all", None)
                    if callable(inner_submit_all):
                        inner_submit_all(candidates=[canonical], claim_spec=canonical_cs)
                    confirmed = self._inner_confirmed(inner, canonical, canonical_cs)
            except Exception:  # noqa: BLE001
                confirmed = False
            # Give the job back when nothing was queued
            if not confirmed:
                self._refund_once(chash)
            outcomes.append(SubmitOutcome(candidate_hash=chash, submitted=confirmed))
        return outcomes

    @staticmethod
    def _inner_confirmed(
        inner: object, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> bool:
        """True if the candidate has a real job on the cluster."""
        check = getattr(inner, "has_confirmed_submission", None)
        if not callable(check):
            return True
        try:
            return bool(check(candidate=candidate, claim_spec=claim_spec))
        except Exception:  # noqa: BLE001
            return False

    def _refund_once(self, candidate_hash: str) -> None:
        """Give the job of a candidate back to the budget."""
        if candidate_hash not in self._gate_authorized:
            return
        ledger = self._budget_ledger
        grant = self._canonical_grant()
        if type(ledger) is GrantBudgetLedger and grant is not None:
            try:
                GrantBudgetLedger.release(ledger, grant.grant_content_hash, candidate_hash)
            except Exception:  # noqa: BLE001
                pass
        else:
            self._budget_used = max(0, self._budget_used - 1)
        self._gate_authorized.discard(candidate_hash)

    def collect_once(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact] | None:
        """Check one candidate once, without waiting."""
        inner, canonical, canonical_cs, reason = self._authorize_charge_once(candidate, claim_spec)
        if inner is None:
            return [type(self)._not_submitted(canonical.candidate_hash, reason)]
        from .oracle_stub import StubOracle

        if type(inner) is StubOracle and "run" not in inner.__dict__:
            return StubOracle.collect_once(inner, candidate=canonical, claim_spec=canonical_cs)
        inner_collect = getattr(inner, "collect_once", None)
        if not callable(inner_collect):
            self._refund_once(canonical.candidate_hash)
            return [type(self)._not_submitted(
                canonical.candidate_hash,
                "inner oracle exposes no collect_once — cannot drain non-blocking (counted as an infrastructure failure)",
            )]
        stages = inner_collect(candidate=canonical, claim_spec=canonical_cs)
        if not self._inner_confirmed(inner, canonical, canonical_cs):
            self._refund_once(canonical.candidate_hash)
        return stages

    @staticmethod
    def _not_submitted(candidate_hash: str, reason: str) -> StageArtifact:
        """Stage result of a candidate that was not submitted."""
        chash = str(candidate_hash)
        return StageArtifact(
            candidate_hash=chash,
            stage=StageName.APG,
            status=StageStatus.FAILED,
            failure_label=f"{GRANT_DENIED_LABEL}: {reason}",
            artifacts=[
                HashedArtifact(
                    name="grant.denied",
                    hash=canonical_hash({"candidate": chash, "reason": reason}),
                )
            ],
        )
