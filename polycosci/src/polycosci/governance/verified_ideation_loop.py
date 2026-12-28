"""Runs the whole loop in one process: propose, seal, run MD, certify, and repeat."""

from __future__ import annotations

from typing import NamedTuple, Sequence

from pydantic import BaseModel, ConfigDict

from .agent import RoundFeedback, SearchStrategist
from .certifier import CertificateStatus, certify
from .contracts import (
    CandidateRecord,
    ClaimCertificate,
    ClaimSpec,
    HashedArtifact,
    SearchProgramCard,
    StageArtifact,
    StageName,
    StageStatus,
)
from .eligibility import CandidateEligibilityReport
from .gate import evaluate_gate
from .ledger import FrozenArmRecord
from .mcp_server import (
    CANDIDATE_ELIGIBILITY_TOOLSPEC,
    RESOLVE_TOOLSPEC,
    GovernanceMCPError,
    GovernanceMCPServer,
    OracleCollectResult,
    OracleRunRequest,
    OracleSubmitResult,
)
from .oracle_stub import STUB_INPUT_SOURCE
from .provenance import canonical_hash, verify_candidate_linkage
from .run_store import (
    RoundRecord,
    RunRecord,
    new_run_id,
    save_run,
    utc_now_iso,
)
from .tools import ToolCallRecord, ToolCallStatus
from .tournament import _fake_exec_prov

__all__ = [
    "RoundFeedback",
    "RoundRecord",
    "VerifiedIdeationLoop",
    "run_verified_ideation_loop",
]

# Largest relative standard deviation that passes the quality check
_DEFAULT_REL_STD_MAX = 0.25

# Reasons to stop
_STOP_MAX_ROUNDS = "max_rounds"
_STOP_BUDGET = "budget_exhausted"
_STOP_NO_PROGRESS = "no_progress"


class _RunState(NamedTuple):
    """State of a run, new or loaded from a file."""

    record: RunRecord
    prior_rounds: list[RoundFeedback]
    consumed: int
    consecutive_no_hit: int
    frozen_hashes_seen: set[str]


def _trailing_no_hit(round_records: Sequence[RoundRecord]) -> int:
    """Number of rounds without a new hit at the end of a saved run."""
    count = 0
    for rr in reversed(round_records):
        if rr.failed_stage is not None:
            count += 1
            continue
        if any(c.status is CertificateStatus.HIT for c in rr.certificates):
            break
        count += 1
    return count


class _AdmittedBatch(NamedTuple):
    """The candidates of a round before sealing."""

    round_index: int
    card: SearchProgramCard
    batch: list[CandidateRecord]
    eligibility_report_hash: str
    tool_calls: list[ToolCallRecord]
    proposed_at: str


def _serialize_admitted(ab: _AdmittedBatch) -> dict:
    """Turn an ``_AdmittedBatch`` into plain values."""
    return {
        "round_index": ab.round_index,
        "card": ab.card.model_dump(mode="json"),
        "batch": [c.model_dump(mode="json") for c in ab.batch],
        "eligibility_report_hash": ab.eligibility_report_hash,
        "tool_calls": [tc.model_dump(mode="json") for tc in ab.tool_calls],
        "proposed_at": ab.proposed_at,
    }


def _deserialize_admitted(data: dict) -> _AdmittedBatch:
    """Build an ``_AdmittedBatch`` from saved values."""
    return _AdmittedBatch(
        round_index=int(data["round_index"]),
        card=SearchProgramCard.model_validate(data["card"]),
        batch=[CandidateRecord.model_validate(c) for c in data.get("batch", [])],
        eligibility_report_hash=str(data.get("eligibility_report_hash", "")),
        tool_calls=[
            ToolCallRecord.model_validate(tc) for tc in data.get("tool_calls", [])
        ],
        proposed_at=str(data.get("proposed_at", "")),
    )


def _scientific_status_counts(
    certificates: Sequence[ClaimCertificate],
) -> dict[str, int]:
    """Count the statuses of a round without infrastructure failures."""
    counts: dict[str, int] = {}
    for cert in certificates:
        if cert.status is CertificateStatus.INFRA_FAILURE:
            continue
        key = cert.status.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _infra_failure_count(certificates: Sequence[ClaimCertificate]) -> int:
    """Count the infrastructure failures of a round."""
    return sum(
        1 for c in certificates if c.status is CertificateStatus.INFRA_FAILURE
    )


class VerifiedIdeationLoop(BaseModel):
    """The loop of proposing, sealing, running MD, and certifying."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    strategist: SearchStrategist
    server: GovernanceMCPServer
    claim_spec: ClaimSpec
    gnn_map_meta: dict
    universe_schema: dict
    max_rounds: int
    md_budget: int
    k: int
    # Largest relative standard deviation
    rel_std_max: float = _DEFAULT_REL_STD_MAX
    # Stop after this many rounds without a hit
    no_progress_patience: int | None = None
    # Name of the run folder
    run_id: str | None = None

    def _init_run_state(self, resume_record: RunRecord | None) -> _RunState:
        """Start a new run or continue a saved one."""
        if resume_record is None:
            record = RunRecord(
                run_id=self.run_id or new_run_id(),
                created_at=utc_now_iso(),
                status="draft",
                claimspec=self.claim_spec,
                md_budget_total=self.md_budget,
            )
            return _RunState(record, [], 0, 0, set())
        record = resume_record
        record.md_budget_total = self.md_budget
        prior_rounds = [
            RoundFeedback(
                round=rr.round_index,
                card_summary=_card_summary(rr.card),
                status_counts=dict(rr.status_counts),
                n_frozen=rr.n_promoted,
                n_infra_failure=rr.n_infra_failure,
            )
            for rr in record.round_records
            if rr.failed_stage is None
        ]
        frozen_hashes_seen = {
            h for rr in record.round_records for h in rr.frozen_candidate_hashes
        }
        return _RunState(
            record=record,
            prior_rounds=prior_rounds,
            consumed=record.md_budget_consumed,
            consecutive_no_hit=_trailing_no_hit(record.round_records),
            frozen_hashes_seen=frozen_hashes_seen,
        )

    def run(
        self, *, runs_root: str | None = None, resume_record: RunRecord | None = None
    ) -> RunRecord:
        """Run the loop and return its record."""
        runs_root = runs_root if runs_root is not None else _default_runs_root()
        # New or saved state
        state = self._init_run_state(resume_record)
        record = state.record
        prior_rounds: list[RoundFeedback] = state.prior_rounds
        consumed = state.consumed
        consecutive_no_hit = state.consecutive_no_hit
        final_status = _STOP_MAX_ROUNDS
        # Candidates that were already sealed
        frozen_hashes_seen: set[str] = state.frozen_hashes_seen

        # Finish the interrupted round first
        if resume_record is not None and record.pending_round is not None:
            round_record, n_new_hits = self._freeze_and_verify(
                _deserialize_admitted(record.pending_round),
                prior_rounds=list(prior_rounds),
            )
            record.pending_round = None
            consumed, consecutive_no_hit = self._commit_round(
                runs_root=runs_root,
                record=record,
                round_record=round_record,
                n_new_hits=n_new_hits,
                prior_rounds=prior_rounds,
                frozen_hashes_seen=frozen_hashes_seen,
                consumed=consumed,
                consecutive_no_hit=consecutive_no_hit,
            )
            stop = self._terminal_stop(consumed, consecutive_no_hit)
            if stop is not None:
                record.final_status = stop
                record.status = stop
                save_run(runs_root, record)
                return record

        for round_index in range(record.current_round, self.max_rounds):
            remaining = self.md_budget - consumed
            if remaining <= 0:
                final_status = _STOP_BUDGET
                break

            outcome = self._propose_resolve_eligibility(
                round_index=round_index,
                prior_rounds=list(prior_rounds),
                budget_remaining=remaining,
                frozen_hashes_seen=frozen_hashes_seen,
            )
            if isinstance(outcome, _AdmittedBatch):
                # Save the candidates before MD
                record.pending_round = _serialize_admitted(outcome)
                save_run(runs_root, record)
                round_record, n_new_hits = self._freeze_and_verify(
                    outcome, prior_rounds=list(prior_rounds)
                )
                record.pending_round = None
            else:
                # A step failed before sealing
                round_record, n_new_hits = outcome

            consumed, consecutive_no_hit = self._commit_round(
                runs_root=runs_root,
                record=record,
                round_record=round_record,
                n_new_hits=n_new_hits,
                prior_rounds=prior_rounds,
                frozen_hashes_seen=frozen_hashes_seen,
                consumed=consumed,
                consecutive_no_hit=consecutive_no_hit,
            )

            stop = self._terminal_stop(consumed, consecutive_no_hit)
            if stop is not None:
                final_status = stop
                break
        else:
            # All rounds are done
            final_status = _STOP_MAX_ROUNDS

        record.final_status = final_status
        record.status = final_status
        save_run(runs_root, record)
        return record

    def _propose_resolve_eligibility(
        self,
        *,
        round_index: int,
        prior_rounds: list[RoundFeedback],
        budget_remaining: int,
        frozen_hashes_seen: set[str],
    ) -> "_AdmittedBatch | tuple[RoundRecord, int]":
        """Propose a search, find the candidates, check them, and limit their number."""
        proposed_at = utc_now_iso()
        tool_calls: list[ToolCallRecord] = []

        # 1. Propose a search
        card = self.strategist.propose(
            claim_spec=self.claim_spec,
            gnn_map_meta=self.gnn_map_meta,
            universe_schema=self.universe_schema,
            prior_rounds=prior_rounds or None,
        )

        # 2. Find the matching polymers
        try:
            resolve_result = self.server.dispatch("resolve", {"card": card})
        except GovernanceMCPError as exc:
            tool_calls.append(_failed_tool_record(RESOLVE_TOOLSPEC.name, exc))
            return self._failed_stage_round(
                round_index=round_index,
                card=card,
                prior_rounds=prior_rounds,
                tool_calls=tool_calls,
                proposed_at=proposed_at,
                failed_stage="resolve",
            )
        tool_calls.append(resolve_result.record)
        if resolve_result.record.status is not ToolCallStatus.OK:
            return self._failed_stage_round(
                round_index=round_index,
                card=card,
                prior_rounds=prior_rounds,
                tool_calls=tool_calls,
                proposed_at=proposed_at,
                failed_stage="resolve",
            )
        resolved: list[CandidateRecord] = list(resolve_result.output or [])

        # 3. Check which are eligible
        try:
            elig_result = self.server.dispatch("candidate_eligibility", {})
        except GovernanceMCPError as exc:
            tool_calls.append(
                _failed_tool_record(CANDIDATE_ELIGIBILITY_TOOLSPEC.name, exc)
            )
            return self._failed_stage_round(
                round_index=round_index,
                card=card,
                prior_rounds=prior_rounds,
                tool_calls=tool_calls,
                proposed_at=proposed_at,
                failed_stage="eligibility",
            )
        tool_calls.append(elig_result.record)
        eligibility_report_hash = ""
        if (
            elig_result.record.status is ToolCallStatus.OK
            and isinstance(elig_result.output, CandidateEligibilityReport)
        ):
            report = elig_result.output
            eligibility_report_hash = report.report_hash
            eligible_by_hash = {
                c.candidate_hash: c
                for records in report.eligible_by_arena.values()
                for c in records
            }
        else:
            # Without a report, nothing is sealed
            return self._failed_stage_round(
                round_index=round_index,
                card=card,
                prior_rounds=prior_rounds,
                tool_calls=tool_calls,
                proposed_at=proposed_at,
                failed_stage="eligibility",
            )

        # 4. Remove repeats and limit the number
        seen_this_round: set[str] = set()
        eligible: list[CandidateRecord] = []
        for c in resolved:
            ch = c.candidate_hash
            if (
                ch in eligible_by_hash
                and ch not in frozen_hashes_seen
                and ch not in seen_this_round
            ):
                seen_this_round.add(ch)
                eligible.append(eligible_by_hash[ch])
        cap = max(0, min(self.k, budget_remaining))
        batch = eligible[:cap]
        return _AdmittedBatch(
            round_index=round_index,
            card=card,
            batch=batch,
            eligibility_report_hash=eligibility_report_hash,
            tool_calls=tool_calls,
            proposed_at=proposed_at,
        )

    def _freeze_and_verify(
        self, ab: "_AdmittedBatch", *, prior_rounds: list[RoundFeedback]
    ) -> tuple[RoundRecord, int]:
        """Seal the candidates, run MD, and certify."""
        round_index = ab.round_index
        card = ab.card
        batch = ab.batch
        eligibility_report_hash = ab.eligibility_report_hash
        tool_calls = list(ab.tool_calls)
        proposed_at = ab.proposed_at

        prov = card.provenance

        # 5. Seal
        freeze_result = self.server.dispatch(
            "freeze",
            {
                "arm_name": card.arm_name or "llm_search_strategist",
                "search_program_card": card,
                "candidate_records": batch,
                "llm_model": prov.llm_model,
                "prompt_hash": prov.prompt_hash,
                "eligibility_report_hash": eligibility_report_hash,
            },
        )
        tool_calls.append(freeze_result.record)
        frozen = freeze_result.output
        # Sealing failed
        if freeze_result.record.status is not ToolCallStatus.OK or not isinstance(
            frozen, FrozenArmRecord
        ):
            return self._failed_stage_round(
                round_index=round_index,
                card=card,
                prior_rounds=prior_rounds,
                tool_calls=tool_calls,
                proposed_at=proposed_at,
                failed_stage="freeze",
            )

        # 6. Run MD
        stage_by_hash: dict[str, list[StageArtifact]] = {}
        oracle_tool_calls: list[ToolCallRecord] = []
        if batch:
            submit_result = self.server.dispatch(
                "adept_oracle_run",
                OracleRunRequest(
                    frozen_arm=frozen,
                    candidate_records=batch,
                    claim_spec=self.claim_spec,
                ),
            )
            assert isinstance(submit_result, OracleSubmitResult)  # noqa: S101
            oracle_tool_calls.extend(submit_result.tool_calls)
            seal = frozen.frozen_content_hash
            # Wait for all results
            collect_calls = self._drain_round(seal)
            oracle_tool_calls.extend(collect_calls)
            # Read the results
            members = self.server.round_evidence_members(seal)
            if members is not None:
                stage_by_hash = {rec.candidate_hash: arts for rec, arts in members}
        tool_calls.extend(oracle_tool_calls)

        # 7. Certify
        by_hash = {c.candidate_hash: c for c in batch}
        certificates: list[ClaimCertificate] = []
        n_new_hits = 0
        # Whether the results come from the demo oracle
        round_is_synthetic = False
        for candidate_hash in frozen.candidate_hashes:
            candidate = by_hash[candidate_hash]
            if candidate_hash in stage_by_hash:
                artifacts = stage_by_hash[candidate_hash]
            else:
                # The run failed outside the simulation
                artifacts = [_synth_infra_stage(candidate)]
            round_is_synthetic = round_is_synthetic or _oracle_source_is_synthetic(artifacts)
            # Placeholder record of the run
            exec_prov = _fake_exec_prov(
                candidate=candidate, artifacts=artifacts, synthetic_harness=True
            )
            cert = self._certify_candidate(
                candidate, artifacts, exec_prov=exec_prov
            )
            certificates.append(cert)
            if cert.status is CertificateStatus.HIT:
                n_new_hits += 1

        # Nothing was sealed, so there is no source
        round_source = (
            _source_badge(round_is_synthetic)
            if frozen.candidate_hashes
            else _SOURCE_BADGE_NONE
        )
        round_record = RoundRecord(
            round_index=round_index,
            card=card,
            frozen_content_hash=frozen.frozen_content_hash,
            frozen_candidate_hashes=list(frozen.candidate_hashes),
            certificates=certificates,
            certificate_source=round_source,
            status_counts=_scientific_status_counts(certificates),
            n_infra_failure=_infra_failure_count(certificates),
            eligibility_report_hash=eligibility_report_hash,
            tool_calls=tool_calls,
            failed_stage=None,
            prior_round_feedback=list(prior_rounds),
            n_promoted=len(batch),
            proposed_at=proposed_at,
        )
        return round_record, n_new_hits

    def _commit_round(
        self,
        *,
        runs_root: str,
        record: RunRecord,
        round_record: RoundRecord,
        n_new_hits: int,
        prior_rounds: list[RoundFeedback],
        frozen_hashes_seen: set[str],
        consumed: int,
        consecutive_no_hit: int,
    ) -> tuple[int, int]:
        """Add a finished round to the record and save it."""
        record.round_records.append(round_record)
        consumed += round_record.n_promoted
        record.md_budget_consumed = consumed
        record.current_round = round_record.round_index + 1
        frozen_hashes_seen.update(round_record.frozen_candidate_hashes)
        # Save after every round
        save_run(runs_root, record)
        if round_record.failed_stage is None:
            prior_rounds.append(
                RoundFeedback(
                    round=round_record.round_index,
                    card_summary=_card_summary(round_record.card),
                    status_counts=dict(round_record.status_counts),
                    n_frozen=round_record.n_promoted,
                    n_infra_failure=round_record.n_infra_failure,
                )
            )
        consecutive_no_hit = consecutive_no_hit + 1 if n_new_hits == 0 else 0
        return consumed, consecutive_no_hit

    def _terminal_stop(self, consumed: int, consecutive_no_hit: int) -> str | None:
        """The reason to stop after a round, or ``None``."""
        if (
            self.no_progress_patience is not None
            and consecutive_no_hit >= self.no_progress_patience
        ):
            return _STOP_NO_PROGRESS
        if consumed >= self.md_budget:
            return _STOP_BUDGET
        return None

    def _failed_stage_round(
        self,
        *,
        round_index: int,
        card: SearchProgramCard,
        prior_rounds: list[RoundFeedback],
        tool_calls: list[ToolCallRecord],
        proposed_at: str,
        failed_stage: str,
    ) -> tuple[RoundRecord, int]:
        """The record of a round whose step failed."""
        round_record = RoundRecord(
            round_index=round_index,
            card=card,
            frozen_content_hash="",
            frozen_candidate_hashes=[],
            certificates=[],
            certificate_source=_SOURCE_BADGE_NONE,
            status_counts={},
            n_infra_failure=0,
            eligibility_report_hash="",
            tool_calls=tool_calls,
            failed_stage=failed_stage,
            prior_round_feedback=list(prior_rounds),
            n_promoted=0,
            proposed_at=proposed_at,
        )
        return round_record, 0

    def _drain_round(self, seal: str) -> list[ToolCallRecord]:
        """Collect until no candidate is open."""
        calls: list[ToolCallRecord] = []
        # Largest number of passes
        max_passes = 1
        ev = self.server._round_evidence.get(seal)
        if ev is not None:
            max_passes = ev.n_total + 1
        for _ in range(max(1, max_passes)):
            result = self.server.dispatch("adept_oracle_collect", {"frozen_content_hash": seal})
            assert isinstance(result, OracleCollectResult)  # noqa: S101
            calls.extend(result.tool_calls)
            if result.n_pending == 0:
                break
        return calls

    def _certify_candidate(
        self,
        candidate: CandidateRecord,
        artifacts: list[StageArtifact],
        *,
        exec_prov,
    ) -> ClaimCertificate:
        """Certify one candidate."""
        gate = evaluate_gate(
            candidate=candidate,
            stage_artifacts=artifacts,
            exec_prov=exec_prov,
            claim_spec=self.claim_spec,
            rel_std_max=self.rel_std_max,
        )
        linkage_errors = verify_candidate_linkage(
            candidate, artifacts, None, exec_prov, gate
        )
        if linkage_errors:
            raise ValueError(
                "candidate linkage inconsistency for "
                f"'{candidate.candidate_hash}': " + "; ".join(linkage_errors)
            )
        return certify(
            claim_spec=self.claim_spec,
            candidate=candidate,
            stage_artifacts=artifacts,
            score_prov=None,
            exec_prov=exec_prov,
            gate=gate,
            input_source=(
                STUB_INPUT_SOURCE if _oracle_source_is_synthetic(artifacts) else None
            ),
        )


# Where the evidence of a round comes from
_SOURCE_BADGE_STUB = "STUB"
_SOURCE_BADGE_ADEPT = "ADEPT"
_SOURCE_BADGE_NONE = "none"


def _oracle_source_is_synthetic(artifacts: Sequence[StageArtifact]) -> bool:
    """True if the results come from the demo oracle."""
    return any(a.synthetic for a in artifacts)


def _source_badge(synthetic: bool) -> str:
    """The source name: STUB or ADEPT."""
    return _SOURCE_BADGE_STUB if synthetic else _SOURCE_BADGE_ADEPT


def _failed_tool_record(tool_name: str, exc: Exception) -> ToolCallRecord:
    """Record of a tool call that raised an error."""
    return ToolCallRecord(
        tool_name=tool_name,
        tool_version="1",
        input_sha256="",
        output_sha256="",
        status=ToolCallStatus.FAILED,
        error=f"{type(exc).__name__}: {exc}",
    )


def _synth_infra_stage(candidate: CandidateRecord) -> StageArtifact:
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
                hash=canonical_hash(
                    [candidate.candidate_hash, "oracle_tool_failed"]
                ),
            )
        ],
    )


def _card_summary(card: SearchProgramCard | None) -> str:
    """The name of the card for the feedback of the next round."""
    if card is None:
        return ""
    return card.search_program_id or card.arm_name or "card"


def _default_runs_root() -> str:
    """The default ``runs`` folder."""
    from .run_store import default_runs_root

    return str(default_runs_root())


def run_verified_ideation_loop(
    *,
    strategist: SearchStrategist,
    server: GovernanceMCPServer,
    claim_spec: ClaimSpec,
    gnn_map_meta: dict,
    universe_schema: dict,
    max_rounds: int,
    md_budget: int,
    k: int,
    rel_std_max: float = _DEFAULT_REL_STD_MAX,
    no_progress_patience: int | None = None,
    runs_root: str | None = None,
    resume_record: RunRecord | None = None,
) -> RunRecord:
    """Build the loop and run it."""
    loop = VerifiedIdeationLoop(
        strategist=strategist,
        server=server,
        claim_spec=claim_spec,
        gnn_map_meta=gnn_map_meta,
        universe_schema=universe_schema,
        max_rounds=max_rounds,
        md_budget=md_budget,
        k=k,
        rel_std_max=rel_std_max,
        no_progress_patience=no_progress_patience,
    )
    return loop.run(runs_root=runs_root, resume_record=resume_record)
