"""Runs several selection methods (arms) on the same polymers and counts their hits."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, computed_field

from .arms import Arm
from .certifier import certify
from .contracts import (
    CandidateRecord,
    CardProvenance,
    CertificateStatus,
    ClaimCertificate,
    ClaimSpec,
    ExecutionProvenanceRecord,
    HashedArtifact,
    SearchProgramCard,
    SelectionCriterion,
    StageArtifact,
    StageName,
    StageStatus,
)
from .arena import Arena, ArenaPartitioner, partition_universe
from .eligibility import CandidateEligibilityReport, candidate_eligibility
from .gate import evaluate_gate
from .ledger import (
    FrozenArmRecord,
    freeze_arm,
    verify_frozen_before_md,
)
from .provenance import (
    canonical_hash,
    record_execution_provenance,
    verify_candidate_linkage,
)
from .resolver import Surrogate, TrainingSet
from .tools import (
    ADEPT_ORACLE_TOOLSPEC,
    CANDIDATE_ELIGIBILITY_TOOLSPEC,
    ToolCallRecord,
    ToolCallStatus,
    record_tool_call,
)

# Model name for arms without an LLM
BASELINE_LLM_MODEL = "baseline"

# Charge method of the placeholder run record
_FAKE_CHARGE_METHOD = "GASTEIGER"


@runtime_checkable
class Oracle(Protocol):
    """Runs one candidate and returns its stage results."""

    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]: ...


class EligibilityGateError(ValueError):
    """The eligibility check failed, so no arm can run."""

    def __init__(self, message: str, record: ToolCallRecord) -> None:
        super().__init__(message)
        self.record = record


# Statuses that count as "no claim"
_NO_CLAIM_STATUSES: tuple[CertificateStatus, ...] = (
    CertificateStatus.HIT_OUT_OF_WINDOW,
    CertificateStatus.BOUNDARY,
    CertificateStatus.VERIFIER_ENVELOPE_FAILURE,
    CertificateStatus.NO_CLAIM,
    CertificateStatus.PROMISING,
    CertificateStatus.NOT_ELIGIBLE,
)

# Statuses that are counted on their own
_HEADLINE_STATUSES: tuple[CertificateStatus, ...] = (
    CertificateStatus.HIT,
    CertificateStatus.MD_NEGATIVE,
    CertificateStatus.INFRA_FAILURE,
)

# Every status must be in exactly one of the two groups
assert set(_HEADLINE_STATUSES).isdisjoint(_NO_CLAIM_STATUSES), (
    "tournament status partition overlaps: a headline status is also in "
    "_NO_CLAIM_STATUSES"
)
assert set(_HEADLINE_STATUSES) | set(_NO_CLAIM_STATUSES) == set(
    CertificateStatus
), (
    "tournament status partition is NOT exhaustive — a CertificateStatus is "
    "unclassified; place it in a headline bucket or _NO_CLAIM_STATUSES"
)


class ArmResult(BaseModel):
    """The result of one arm."""

    arm_name: str
    frozen_arm: FrozenArmRecord
    certificates: list[ClaimCertificate] = Field(default_factory=list)
    n_promoted: int = 0
    status_breakdown: dict[str, int] = Field(default_factory=dict)
    n_usable_hits: int = 0
    n_md_negative: int = 0
    n_no_claim: int = 0
    n_infra_failure: int = 0
    # Every tool call of the arm, in order
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    # The arena of this result
    arena: Arena | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_evidence_bearing(self) -> int:
        """Number of candidates with MD evidence."""
        return self.n_promoted - self.n_infra_failure

    @computed_field  # type: ignore[prop-decorator]
    @property
    def usable_hit_rate(self) -> float | None:
        """Usable hits per MD job."""
        return self.n_usable_hits / self.n_promoted if self.n_promoted else None


def _placeholder_card(arm_name: str) -> SearchProgramCard:
    """A placeholder card for an arm without an LLM."""
    criterion = SelectionCriterion()
    return SearchProgramCard(
        search_program_id=f"baseline:{arm_name}",
        arm_name=arm_name,
        selection_criterion=criterion,
        target_region_rationale="baseline arm — no LLM rationale",
        why_gnn_blind="baseline arm — no LLM rationale",
        expected_constraint_tradeoff="baseline arm — no LLM rationale",
        expected_verifier_risk="baseline arm — no LLM rationale",
        references_or_motif_source="baseline arm — no LLM rationale",
        provenance=CardProvenance(
            llm_model=BASELINE_LLM_MODEL,
            prompt_hash="",
            output_hash=canonical_hash(criterion.model_dump()),
        ),
    )


def _fake_exec_prov(
    *,
    candidate: CandidateRecord,
    artifacts: list[StageArtifact],
    synthetic_harness: bool = False,
) -> ExecutionProvenanceRecord:
    """A placeholder record of how a candidate was run."""
    if not synthetic_harness:
        raise ValueError(
            "_fake_exec_prov makes placeholder execution provenance: pass "
            "synthetic_harness=True ONLY from an explicitly synthetic "
            "tournament/pilot/loop run. round_certify.certify_one takes the "
            "exec_prov that the oracle read from the real run, or None "
            "(reported as MISSING)."
        )
    run_id = f"run:{candidate.candidate_hash}"
    artifact_hashes = [a.hash for art in artifacts for a in art.artifacts]
    parsed_output_hash = canonical_hash(
        {"candidate": candidate.candidate_hash, "artifacts": artifact_hashes}
    )
    return record_execution_provenance(
        candidate_hash=candidate.candidate_hash,
        run_id=run_id,
        requested_charge_method=_FAKE_CHARGE_METHOD,
        realized_charge_method=_FAKE_CHARGE_METHOD,
        force_field_version="GAFF2",
        lammps_version="ADEPT",
        apg_version="ADEPT",
        seed=0,
        raw_log_hash=canonical_hash({"raw": run_id}),
        parsed_output_hash=parsed_output_hash,
    )


def _status_breakdown(
    certificates: list[ClaimCertificate],
) -> dict[str, int]:
    """Number of candidates with each status."""
    counts = {s.value: 0 for s in CertificateStatus}
    for cert in certificates:
        counts[cert.status.value] += 1
    return counts


def _rollups(breakdown: dict[str, int]) -> tuple[int, int, int, int]:
    """Sum up the counts as ``(usable_hits, md_negative, no_claim, infra_failure)``."""
    n_hits = breakdown[CertificateStatus.HIT.value]
    n_neg = breakdown[CertificateStatus.MD_NEGATIVE.value]
    n_infra = breakdown[CertificateStatus.INFRA_FAILURE.value]
    n_no_claim = sum(breakdown[s.value] for s in _NO_CLAIM_STATUSES)
    return n_hits, n_neg, n_no_claim, n_infra


def _tally(
    certificates: list[ClaimCertificate],
) -> tuple[int, int, int, int]:
    """Count the certificates as ``(usable_hits, md_negative, no_claim, infra_failure)``."""
    return _rollups(_status_breakdown(certificates))


def _validated_oracle_run(
    oracle: Oracle,
    candidate: CandidateRecord,
    claim_spec: ClaimSpec,
) -> list[StageArtifact]:
    """Run the oracle and check that it returned a list of stage results."""
    result = oracle.run(candidate=candidate, claim_spec=claim_spec)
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
    return result


def _universe_digest(records: list[CandidateRecord]) -> str:
    """Hash of a set of candidates."""
    return canonical_hash([r.candidate_hash for r in records])


def _validated_select(
    arm: Arm,
    *,
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
    training_set: TrainingSet,
    k: int,
    extra: dict,
) -> list[CandidateRecord]:
    """Run an arm's selection and check that it returned at most k candidates."""
    reserved = {"claim_spec", "universe", "surrogate", "training_set", "k"}
    collision = reserved & set(extra)
    if collision:
        raise ValueError(
            f"select_kwargs {sorted(collision)} collide with reserved arm.select "
            "arguments; rename or drop them"
        )
    result = arm.select(
        claim_spec=claim_spec,
        universe=universe,
        surrogate=surrogate,
        training_set=training_set,
        k=k,
        **extra,
    )
    if not isinstance(result, list):
        raise TypeError(
            f"arm '{arm.name}' select returned {type(result).__name__}, "
            "expected list[CandidateRecord]"
        )
    for idx, rec in enumerate(result):
        if not isinstance(rec, CandidateRecord):
            raise TypeError(
                f"arm '{arm.name}' select element {idx} is {type(rec).__name__}, "
                "expected CandidateRecord"
            )
    if len(result) > max(k, 0):
        raise ValueError(
            f"arm '{arm.name}' select returned {len(result)} records, exceeds k={k}"
        )
    return result


def _assert_admissible(
    candidates: list[CandidateRecord],
    eligible_by_hash: dict[str, CandidateRecord],
) -> list[CandidateRecord]:
    """Check that every selected candidate is eligible."""
    seen: set[str] = set()
    outsiders: list[str] = []
    tampered: list[str] = []
    dups: list[str] = []
    for c in candidates:
        if c.candidate_hash in seen:
            dups.append(c.candidate_hash)
            continue
        seen.add(c.candidate_hash)
        canonical = eligible_by_hash.get(c.candidate_hash)
        if canonical is None:
            outsiders.append(c.candidate_hash)
        elif c != canonical:
            tampered.append(c.candidate_hash)
    problems: list[str] = []
    if outsiders:
        problems.append(f"outside the eligible arena universe: {sorted(outsiders)}")
    if tampered:
        problems.append(
            f"hash-valid but content-tampered vs canonical: {sorted(tampered)}"
        )
    if dups:
        problems.append(
            f"duplicate selection (would double-submit to MD): {sorted(set(dups))}"
        )
    if problems:
        raise ValueError(
            "arm selection not admissible (never frozen / sent to MD): "
            + "; ".join(problems)
        )
    return [eligible_by_hash[c.candidate_hash] for c in candidates]


def _aborted_arm_result(
    *,
    arm: Arm,
    card: SearchProgramCard,
    llm_model: str,
    prompt_hash: str,
    tool_calls: list[ToolCallRecord],
    arena: Arena | None,
    eligibility_report_hash: str,
) -> ArmResult:
    """The result of an arm whose selection or check failed."""
    frozen = freeze_arm(
        arm_name=arm.name,
        search_program_card=card,
        candidate_records=[],
        llm_model=llm_model,
        prompt_hash=prompt_hash,
        eligibility_report_hash=eligibility_report_hash,
        arena_label=arena.value if arena is not None else "",
    )
    breakdown = _status_breakdown([])
    n_hits, n_neg, n_no_claim, n_infra = _rollups(breakdown)
    return ArmResult(
        arm_name=arm.name,
        frozen_arm=frozen,
        certificates=[],
        n_promoted=0,
        status_breakdown=breakdown,
        n_usable_hits=n_hits,
        n_md_negative=n_neg,
        n_no_claim=n_no_claim,
        n_infra_failure=n_infra,
        tool_calls=tool_calls,
        arena=arena,
    )


def run_arm(
    *,
    arm: Arm,
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
    training_set: TrainingSet,
    oracle: Oracle,
    k: int,
    rel_std_max: float,
    llm_model: str = "baseline",
    prompt_hash: str = "",
    search_program_card: SearchProgramCard | None = None,
    select_kwargs: dict | None = None,
    arena: Arena | None = None,
    eligibility_record: ToolCallRecord | None = None,
    eligibility_report_hash: str = "",
) -> ArmResult:
    """Run one arm: select, check, seal, run MD, and certify."""
    tool_calls: list[ToolCallRecord] = (
        [eligibility_record] if eligibility_record is not None else []
    )
    card = search_program_card or _placeholder_card(arm.name)
    extra = dict(select_kwargs or {})

    # 1. Select the candidates
    action_tool = arm.action_tool
    if action_tool is not None:
        select_call = record_tool_call(
            spec=action_tool,
            inputs={
                "arm": arm.name,
                "claim_property": claim_spec.property,
                "k": k,
                "n_universe": len(universe),
                "universe_digest": _universe_digest(universe),
            },
            run=lambda: _validated_select(
                arm,
                claim_spec=claim_spec,
                universe=universe,
                surrogate=surrogate,
                training_set=training_set,
                k=k,
                extra=extra,
            ),
        )
        tool_calls.append(select_call.record)
        if select_call.record.status is not ToolCallStatus.OK or not isinstance(
            select_call.output, list
        ):
            return _aborted_arm_result(
                arm=arm,
                card=card,
                llm_model=llm_model,
                prompt_hash=prompt_hash,
                tool_calls=tool_calls,
                arena=arena,
                eligibility_report_hash=eligibility_report_hash,
            )
        candidates = select_call.output
    else:
        candidates = _validated_select(
            arm,
            claim_spec=claim_spec,
            universe=universe,
            surrogate=surrogate,
            training_set=training_set,
            k=k,
            extra=extra,
        )

    # 2. Check the selected candidates
    eligible_by_hash = {c.candidate_hash: c for c in universe}
    admit_call = record_tool_call(
        spec=CANDIDATE_ELIGIBILITY_TOOLSPEC,
        inputs={
            "arm": arm.name,
            "n_selected": len(candidates),
            "selected_digest": _universe_digest(candidates),
            "eligible_digest": _universe_digest(universe),
        },
        run=lambda: _assert_admissible(candidates, eligible_by_hash),
    )
    if admit_call.record.status is not ToolCallStatus.OK or not isinstance(
        admit_call.output, list
    ):
        tool_calls.append(admit_call.record)
        return _aborted_arm_result(
            arm=arm,
            card=card,
            llm_model=llm_model,
            prompt_hash=prompt_hash,
            tool_calls=tool_calls,
            arena=arena,
            eligibility_report_hash=eligibility_report_hash,
        )
    promoted = admit_call.output

    # 3. Seal the candidates
    frozen = freeze_arm(
        arm_name=arm.name,
        search_program_card=card,
        candidate_records=promoted,
        llm_model=llm_model,
        prompt_hash=prompt_hash,
        eligibility_report_hash=eligibility_report_hash,
        arena_label=arena.value if arena is not None else "",
    )

    # 4. Run and certify each candidate
    certificates: list[ClaimCertificate] = []
    all_artifacts: list[StageArtifact] = []
    for candidate in promoted:
        oracle_call = record_tool_call(
            spec=ADEPT_ORACLE_TOOLSPEC,
            inputs={"candidate": candidate, "claim_spec": claim_spec},
            run=lambda candidate=candidate: _validated_oracle_run(
                oracle, candidate, claim_spec
            ),
        )
        tool_calls.append(oracle_call.record)
        oracle_output = oracle_call.output
        if oracle_call.record.status is ToolCallStatus.OK and isinstance(
            oracle_output, list
        ):
            artifacts = oracle_output
        else:
            error = oracle_call.record.error or "oracle_tool_failed"
            artifacts = [
                StageArtifact(
                    candidate_hash=candidate.candidate_hash,
                    stage=StageName.APG,
                    status=StageStatus.FAILED,
                    failure_label=f"infra_oracle_tool_failed: {error}",
                    artifacts=[
                        HashedArtifact(
                            name="infra.error",
                            hash=canonical_hash(
                                [
                                    candidate.candidate_hash,
                                    "oracle_tool_failed",
                                    oracle_call.record.input_sha256,
                                ]
                            ),
                        )
                    ],
                )
            ]
        all_artifacts.extend(artifacts)

        exec_prov = _fake_exec_prov(
            candidate=candidate, artifacts=artifacts, synthetic_harness=True
        )
        gate = evaluate_gate(
            candidate=candidate,
            stage_artifacts=artifacts,
            exec_prov=exec_prov,
            claim_spec=claim_spec,
            rel_std_max=rel_std_max,
        )

        linkage_errors = verify_candidate_linkage(
            candidate, artifacts, None, exec_prov, gate
        )
        if linkage_errors:
            raise ValueError(
                "candidate linkage inconsistency for "
                f"'{candidate.candidate_hash}': " + "; ".join(linkage_errors)
            )

        cert = certify(
            claim_spec=claim_spec,
            candidate=candidate,
            stage_artifacts=artifacts,
            score_prov=None,
            exec_prov=exec_prov,
            gate=gate,
        )
        certificates.append(cert)

    # 5. Results are allowed for sealed candidates only
    posthoc = verify_frozen_before_md(frozen, all_artifacts)
    if posthoc:
        raise ValueError(
            "post-hoc injection detected for arm "
            f"'{arm.name}': " + "; ".join(posthoc)
        )

    # 6. Count the outcomes
    breakdown = _status_breakdown(certificates)
    n_hits, n_neg, n_no_claim, n_infra = _rollups(breakdown)
    return ArmResult(
        arm_name=arm.name,
        frozen_arm=frozen,
        certificates=certificates,
        n_promoted=len(promoted),
        status_breakdown=breakdown,
        n_usable_hits=n_hits,
        n_md_negative=n_neg,
        n_no_claim=n_no_claim,
        n_infra_failure=n_infra,
        tool_calls=tool_calls,
        arena=arena,
    )


def _validated_eligibility(
    *,
    universe: list[CandidateRecord],
    arena_assignment: dict[str, set[Arena]],
    training_set: TrainingSet,
) -> CandidateEligibilityReport:
    """Run the eligibility check and test its report."""
    result = candidate_eligibility(
        universe=universe,
        arena_assignment=arena_assignment,
        training_set=training_set,
    )
    if not isinstance(result, CandidateEligibilityReport):
        raise TypeError(
            f"candidate_eligibility returned {type(result).__name__}, "
            "expected CandidateEligibilityReport"
        )
    if set(result.eligible_by_arena) != {Arena.A, Arena.B}:
        raise ValueError(
            "eligibility report missing an arena bucket: "
            f"{sorted(a.value for a in result.eligible_by_arena)}"
        )
    admitted_canonicals: list[str] = []
    for d in result.decisions:
        if d.accepted != (d.reason is None):
            raise ValueError(
                "eligibility decision accepted/reason mismatch for "
                f"{d.candidate_hash!r} (accepted={d.accepted}, reason={d.reason})"
            )
        if d.accepted:
            if d.arena is None:
                raise ValueError(
                    f"accepted eligibility decision has no arena: {d.candidate_hash!r}"
                )
            admitted_canonicals.append(d.canonical_smiles)
    if len(admitted_canonicals) != len(set(admitted_canonicals)):
        raise ValueError("eligibility admitted a DUPLICATE canonical SMILES")
    return result


def run_tournament(
    *,
    arms: list[Arm],
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
    training_set: TrainingSet,
    oracle: Oracle,
    k: int,
    rel_std_max: float,
    llm_model: str = "baseline",
    prompt_hash: str = "",
    search_program_cards: dict[str, SearchProgramCard] | None = None,
    select_kwargs: dict | None = None,
    arena: Arena | None = None,
    eligibility_record: ToolCallRecord | None = None,
    eligibility_report_hash: str = "",
) -> dict[str, ArmResult]:
    """Run every arm on the same polymers and return ``{arm_name: ArmResult}``."""
    cards = search_program_cards or {}
    results: dict[str, ArmResult] = {}
    for arm in arms:
        card = cards.get(arm.name)
        arm_llm_model = (
            card.provenance.llm_model if card is not None else llm_model
        )
        arm_prompt_hash = (
            card.provenance.prompt_hash if card is not None else prompt_hash
        )
        results[arm.name] = run_arm(
            arm=arm,
            claim_spec=claim_spec,
            universe=universe,
            surrogate=surrogate,
            training_set=training_set,
            oracle=oracle,
            k=k,
            rel_std_max=rel_std_max,
            llm_model=arm_llm_model,
            prompt_hash=arm_prompt_hash,
            search_program_card=card,
            select_kwargs=select_kwargs,
            arena=arena,
            eligibility_record=eligibility_record,
            eligibility_report_hash=eligibility_report_hash,
        )
    return results


def run_two_arena_tournament(
    *,
    arms: list[Arm],
    partitioner: ArenaPartitioner,
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
    training_set: TrainingSet,
    oracle: Oracle,
    k: int,
    rel_std_max: float,
    llm_model: str = "baseline",
    prompt_hash: str = "",
    search_program_cards: dict[str, SearchProgramCard] | None = None,
    select_kwargs: dict | None = None,
    allow_uncertainty_arm: bool = False,
) -> dict[str, dict[Arena, ArmResult]]:
    """Run every arm in both arenas."""
    if not allow_uncertainty_arm and any(a.name == "uncertainty" for a in arms):
        raise ValueError(
            "the 'uncertainty' arm is NOT part of the primary tournament "
            "(the GNN gives no uncertainty); pass "
            "allow_uncertainty_arm=True only for an explicit sensitivity study"
        )

    # 1. Remove duplicate polymers
    seen_by_hash: dict[str, CandidateRecord] = {}
    deduped: list[CandidateRecord] = []
    for candidate in universe:
        kept = seen_by_hash.get(candidate.candidate_hash)
        if kept is None:
            seen_by_hash[candidate.candidate_hash] = candidate
            deduped.append(candidate)
        elif candidate != kept:
            raise ValueError(
                "two universe records share candidate_hash "
                f"{candidate.candidate_hash!r} but DIFFER in content (changed record "
                "/ hash collision); the universe must carry exactly one record per "
                "candidate_hash"
            )

    # 2. Assign each polymer to an arena
    buckets = partition_universe(deduped, partitioner)
    arena_assignment: dict[str, set[Arena]] = {}
    for bucket_arena, records in buckets.items():
        for candidate in records:
            arena_assignment.setdefault(candidate.candidate_hash, set()).add(
                bucket_arena
            )

    # 3. Check which polymers are eligible
    arena_assignment_digest = canonical_hash(
        sorted(
            (h, sorted(a.value for a in arenas))
            for h, arenas in arena_assignment.items()
        )
    )
    elig_call = record_tool_call(
        spec=CANDIDATE_ELIGIBILITY_TOOLSPEC,
        inputs={
            "n_universe": len(deduped),
            "universe_digest": _universe_digest(deduped),
            "arena_assignment_digest": arena_assignment_digest,
        },
        run=lambda: _validated_eligibility(
            universe=deduped,
            arena_assignment=arena_assignment,
            training_set=training_set,
        ),
    )
    if elig_call.record.status is not ToolCallStatus.OK or not isinstance(
        elig_call.output, CandidateEligibilityReport
    ):
        raise EligibilityGateError(
            "candidate_eligibility gate FAILED; the tournament has no admissible "
            "universe: " + (elig_call.record.error or "unknown error"),
            elig_call.record,
        )
    report = elig_call.output

    results: dict[str, dict[Arena, ArmResult]] = {arm.name: {} for arm in arms}
    # 4. Run the arms in each arena
    for arena in (Arena.A, Arena.B):
        per_arm = run_tournament(
            arms=arms,
            claim_spec=claim_spec,
            universe=report.eligible_by_arena[arena],
            surrogate=surrogate,
            training_set=training_set,
            oracle=oracle,
            k=k,
            rel_std_max=rel_std_max,
            llm_model=llm_model,
            prompt_hash=prompt_hash,
            search_program_cards=search_program_cards,
            select_kwargs=select_kwargs,
            arena=arena,
            eligibility_record=elig_call.record,
            eligibility_report_hash=report.report_hash,
        )
        for arm_name, result in per_arm.items():
            results[arm_name][arena] = result
    return results


def run_human_baseline_track(
    *,
    expert_arms: list[Arm],
    partitioner: ArenaPartitioner,
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
    training_set: TrainingSet,
    oracle: Oracle,
    k: int,
    rel_std_max: float,
    llm_model: str = "baseline",
    prompt_hash: str = "",
    select_kwargs: dict | None = None,
    expected_eligibility_report_hash: str | None = None,
    primary_oracle: Oracle | None = None,
) -> dict[str, dict[Arena, ArmResult]]:
    """Run the arm of a human expert."""
    if primary_oracle is not None and oracle is primary_oracle:
        raise ValueError(
            "the human-baseline track must use a DISTINCT oracle instance from the "
            "primary run so their MD submissions / budgets do not entangle (a shared "
            "stateful dedup oracle would attribute a candidate picked by both tracks "
            "to whichever ran first)"
        )
    results = run_two_arena_tournament(
        arms=expert_arms,
        partitioner=partitioner,
        claim_spec=claim_spec,
        universe=universe,
        surrogate=surrogate,
        training_set=training_set,
        oracle=oracle,
        k=k,
        rel_std_max=rel_std_max,
        llm_model=llm_model,
        prompt_hash=prompt_hash,
        select_kwargs=select_kwargs,
    )
    if expected_eligibility_report_hash is not None:
        for per_arena in results.values():
            for result in per_arena.values():
                if (
                    result.frozen_arm.eligibility_report_hash
                    != expected_eligibility_report_hash
                ):
                    raise ValueError(
                        "human-baseline track ran over a DIFFERENT admissible "
                        "universe than the primary — not comparable"
                    )
    return results
