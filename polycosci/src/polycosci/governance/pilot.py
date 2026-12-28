"""Submit one sealed candidate to MD after a signed approval, and certify the result.

Commands: ``python -m polycosci.governance.pilot preview|submit``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .adapters_local import build_candidate
from .certifier import certify
from .contracts import CandidateRecord, ClaimSpec, StageArtifact, StageName, StageStatus
from .freeze import (
    FreezeArtifact,
    FreezeVerificationError,
    FrozenArmEntry,
    load_freeze_artifact,
    verify_freeze_artifact,
)
from .gate import evaluate_gate
from .gated_oracle import GATE_DENIED_LABEL, GatedADEPTOracle
from .md_submission_gate import ApprovalRecord, authorize_md_run
from .oracle_adept import ADEPTOracle
from .oracle_stub import StubOracle
from .provenance import verify_candidate_linkage
from .submission_ledger import SubmissionLedger
from .tournament import _fake_exec_prov

def _shadows_a_type_method(obj: object) -> bool:
    """True if an attribute of the object hides a method of its class."""
    cls = type(obj)
    instance_dict = getattr(obj, "__dict__", {})
    return any(callable(getattr(cls, name, None)) for name in instance_dict)


def _adept_backend_deps_pinned(inner: ADEPTOracle, wrapper: object) -> bool:
    """True if the oracle uses the original ADEPT objects."""
    if getattr(inner, "_sleep", None) is not time.sleep:
        return False
    ledger = getattr(inner, "_submission_ledger", None)
    if ledger is not None and (
        type(ledger) is not SubmissionLedger or _shadows_a_type_method(ledger)
    ):
        return False
    return getattr(wrapper, "_store", None) is None


def _inner_is_trusted(inner: object) -> bool:
    """True if the results of this oracle may be certified."""
    cls = type(inner)
    if cls is StubOracle:
        return not _shadows_a_type_method(inner)
    if cls is ADEPTOracle:
        if _shadows_a_type_method(inner):
            return False
        from polycosci.tools.adept_wrapper import ADEPTWrapper

        wrapper = getattr(inner, "_wrapper", None)
        if type(wrapper) is not ADEPTWrapper:
            return False
        if _shadows_a_type_method(wrapper):
            return False
        return _adept_backend_deps_pinned(inner, wrapper)
    return False


def _candidate_is_canonical(c: object) -> bool:
    """True if the candidate is a plain ``CandidateRecord``."""
    return (
        type(c) is CandidateRecord
        and type(c.candidate_hash) is str
        and type(c.smiles) is str
        and type(c.canonical_smiles) is str
        and type(c.candidate_id) is str
        and type(c.source) is str
    )


def _freeze_is_canonical(fa: object) -> bool:
    """True if the freeze is a plain ``FreezeArtifact``."""
    if type(fa) is not FreezeArtifact:
        return False
    if type(fa.frozen_content_hash) is not str or type(fa.claim_spec_hash) is not str:
        return False
    if type(fa.prereg_path) is not str or type(fa.prereg_sha256) is not str:
        return False
    if type(fa.arena_label) is not str or type(fa.artifact_kind) is not str:
        return False
    if type(fa.claim_spec) is not dict:
        return False
    if type(fa.arms) is not list:
        return False
    for a in fa.arms:
        if type(a) is not FrozenArmEntry:
            return False
        if type(a.arm_name) is not str:
            return False
        if a.program_hash is not None and type(a.program_hash) is not str:
            return False
        if type(a.candidate_hashes) is not list:
            return False
        if not all(type(h) is str for h in a.candidate_hashes):
            return False
    return True


def _canonicalize_gate_inputs(gated: GatedADEPTOracle) -> None:
    """Turn the freeze and the approval into plain values."""
    fa = gated._freeze_artifact
    appr = gated._approval
    if fa is not None and type(fa) is not FreezeArtifact:
        raise PilotError("freeze artifact is not an exact FreezeArtifact (subclass refused)")
    if appr is not None and type(appr) is not ApprovalRecord:
        raise PilotError("approval record is not an exact ApprovalRecord (subclass refused)")
    scalars_before = (gated._expected_hash, gated._budget_used, gated._budget_cap)
    canonical_fa = (
        FreezeArtifact.model_validate(json.loads(fa.model_dump_json())) if fa is not None else None
    )
    canonical_appr = (
        ApprovalRecord.model_validate(json.loads(appr.model_dump_json())) if appr is not None else None
    )
    if (gated._expected_hash, gated._budget_used, gated._budget_cap) != scalars_before:
        raise PilotError("canonicalization mutated scalar gate state (expected_hash / budget)")
    gated._freeze_artifact = canonical_fa
    gated._approval = canonical_appr
    gated._frozen_hashes = frozenset(
        h
        for arm in (canonical_fa.arms if canonical_fa is not None else [])
        for h in arm.candidate_hashes
    )


def _gated_oracle_data_pinned(gated: GatedADEPTOracle) -> bool:
    """True if the data of the checking oracle is plain."""
    if type(gated._frozen_hashes) is not frozenset:
        return False
    if not all(type(h) is str for h in gated._frozen_hashes):
        return False
    if gated._freeze_artifact is not None and not _freeze_is_canonical(gated._freeze_artifact):
        return False
    if gated._approval is not None and (
        type(gated._approval) is not ApprovalRecord
        or type(gated._approval.frozen_content_hash) is not str
    ):
        return False
    if gated._expected_hash is not None and type(gated._expected_hash) is not str:
        return False
    return type(gated._budget_used) is int and type(gated._budget_cap) is int

__all__ = [
    "PilotError",
    "PilotPreview",
    "PilotResult",
    "PILOT_BUDGET_DEFAULT",
    "pilot_preview",
    "run_pilot",
    "load_candidate_pool",
    "resolve_frozen_candidate",
]

# One job per run
PILOT_BUDGET_DEFAULT = 1


class PilotError(Exception):
    """The run cannot continue safely."""


def _enum_value(x: Any) -> str:
    return getattr(x, "value", str(x))


def _frozen_hashes(freeze: FreezeArtifact) -> frozenset[str]:
    """Hashes of all sealed candidates."""
    return frozenset(h for arm in freeze.arms for h in arm.candidate_hashes)


class PilotPreview(BaseModel):
    """What a submission would do."""

    claim_property: str
    objective: str
    candidate_hash: str
    candidate_smiles: str
    frozen_content_hash: str
    expected_hash: str | None
    arena_label: str
    candidate_in_frozen_set: bool
    authorized: bool
    authorization_reason: str
    budget_cap: int
    would_submit: bool = Field(
        description="authorized AND candidate_in_frozen_set — submit only if both hold"
    )


class PilotResult(BaseModel):
    """The result: whether MD ran, and the certificate."""

    submitted: bool
    candidate_hash: str
    certificate: dict[str, Any] = Field(default_factory=dict)
    certificate_status: str
    primary_property: str
    primary_value: float | None = None
    not_submitted_reason: str | None = None
    evidence_oracle: str = Field(
        default="",
        description="The inner oracle class that produced the evidence "
        "('ADEPTOracle' = real MD; 'StubOracle' = synthetic/demo).",
    )


def pilot_preview(
    *,
    freeze: FreezeArtifact,
    expected_hash: str | None,
    approval: ApprovalRecord | None,
    candidate: CandidateRecord,
    claim_spec: ClaimSpec,
    budget_cap: int = PILOT_BUDGET_DEFAULT,
) -> PilotPreview:
    """Check whether the candidate could be submitted, without submitting it."""
    auth = authorize_md_run(
        freeze_artifact=freeze,
        expected_hash=expected_hash,
        approval=approval,
        budget_used=0,
        budget_cap=budget_cap,
        n_requested=1,
    )
    in_set = candidate.candidate_hash in _frozen_hashes(freeze)
    return PilotPreview(
        claim_property=claim_spec.property,
        objective=_enum_value(claim_spec.objective),
        candidate_hash=candidate.candidate_hash,
        candidate_smiles=candidate.smiles,
        frozen_content_hash=freeze.frozen_content_hash,
        expected_hash=expected_hash,
        arena_label=freeze.arena_label,
        candidate_in_frozen_set=in_set,
        authorized=auth.authorized,
        authorization_reason=auth.reason,
        budget_cap=budget_cap,
        would_submit=auth.authorized and in_set,
    )


def _is_gate_denied(artifacts: list[StageArtifact]) -> bool:
    """True if the submission was refused."""
    return (
        len(artifacts) == 1
        and artifacts[0].failure_label is not None
        and artifacts[0].failure_label.startswith(GATE_DENIED_LABEL)
    )


_VERIFIER_STAGES: frozenset[StageName] = frozenset({StageName.FULL_VERIFIER, StageName.TC_FULL})


def _primary_value(artifacts: list[StageArtifact], prop: str) -> float | None:
    """The measured value of the primary property."""
    for art in artifacts:
        if art.stage in _VERIFIER_STAGES and art.status is StageStatus.SUCCESS and prop in art.values:
            return float(art.values[prop])
    return None


def _is_infra_failure(artifacts: list[StageArtifact]) -> bool:
    """True if the run failed outside the simulation."""
    has_infra = any(
        art.status is StageStatus.FAILED
        and art.failure_label is not None
        and art.failure_label.startswith("infra_")
        for art in artifacts
    )
    has_verifier_success = any(
        art.stage in _VERIFIER_STAGES and art.status is StageStatus.SUCCESS for art in artifacts
    )
    return has_infra and not has_verifier_success


def _certify_one(
    claim_spec: ClaimSpec,
    candidate: CandidateRecord,
    artifacts: list[StageArtifact],
    rel_std_max: float,
    *,
    exec_prov,
):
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
        raise PilotError(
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
    )


def run_pilot(
    *,
    gated_oracle: GatedADEPTOracle,
    candidate: CandidateRecord,
    claim_spec: ClaimSpec,
    rel_std_max: float,
    allow_test_oracle: bool = False,
) -> PilotResult:
    """Check, submit, and certify one candidate."""
    if type(gated_oracle) is not GatedADEPTOracle:
        raise PilotError(
            "run_pilot requires a GatedADEPTOracle so the MD-submission gate is "
            f"enforced; got {type(gated_oracle).__name__} (an ungated oracle could "
            "submit real MD without a hash-bound approval)"
        )
    # The checking oracle must be unchanged
    if _shadows_a_type_method(gated_oracle):
        raise PilotError(
            "the GatedADEPTOracle carries an instance-level method shadow (a tampered gate "
            "wrapper); refusing to run — a shadowed authorize/_not_submitted/run could bypass "
            "the approval gate or inject fabricated artifacts for certification"
        )
    # Use plain values
    try:
        _canonicalize_gate_inputs(gated_oracle)
    except PilotError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PilotError(
            f"gate freeze/approval is not canonically serializable: {type(exc).__name__}"
        ) from exc
    if not _gated_oracle_data_pinned(gated_oracle):
        raise PilotError(
            "the GatedADEPTOracle carries a non-standard run-invoked data dependency (a "
            "_frozen_hashes that is not a plain frozenset[str], or a non-exact freeze / approval "
            "/ expected_hash / budget field); refusing to run — an executable dependency could "
            "swap the trusted inner oracle or forge the gate mid-run"
        )
    if gated_oracle.budget_cap != 1:
        raise PilotError(
            "the pilot submits EXACTLY ONE job: the GatedADEPTOracle.budget_cap must be 1, "
            f"got {gated_oracle.budget_cap}"
        )
    # Check the candidate
    if not _candidate_is_canonical(candidate):
        raise PilotError(
            "run_pilot requires a canonical CandidateRecord (exact type with plain-str fields; "
            f"got {type(candidate).__name__}); a duck-typed candidate or a str-subclass field "
            "could run attacker code on attribute access and swap the trusted inner oracle mid-run"
        )
    # Check the claim
    if type(claim_spec) is not ClaimSpec:
        raise PilotError(
            f"run_pilot requires an exact ClaimSpec (got {type(claim_spec).__name__})"
        )
    try:
        claim_spec = ClaimSpec.model_validate(json.loads(claim_spec.model_dump_json()))
    except Exception as exc:  # noqa: BLE001
        raise PilotError(
            f"claim_spec is not canonically serializable: {type(exc).__name__}"
        ) from exc
    inner = gated_oracle.inner
    if not allow_test_oracle and not _inner_is_trusted(inner):
        raise PilotError(
            f"run_pilot's inner oracle must be a real ADEPTOracle with a real ADEPTWrapper "
            f"backend (or a synthetic StubOracle); got {type(inner).__name__}. A fake inner "
            "(or a fake wrapper) would certify fabricated evidence — pass allow_test_oracle=True "
            "only in tests."
        )
    evidence_oracle = type(inner).__name__
    # Submit
    artifacts = GatedADEPTOracle.run(gated_oracle, candidate=candidate, claim_spec=claim_spec)
    if _is_gate_denied(artifacts):
        return PilotResult(
            submitted=False,
            candidate_hash=candidate.candidate_hash,
            certificate={},
            certificate_status="not_submitted",
            primary_property=claim_spec.property,
            primary_value=None,
            not_submitted_reason=artifacts[0].failure_label,
            evidence_oracle=evidence_oracle,
        )
    if _is_infra_failure(artifacts):
        # The run failed outside the simulation
        reason = next(
            (a.failure_label for a in artifacts if a.failure_label and a.failure_label.startswith("infra_")),
            "infra_failure",
        )
        return PilotResult(
            submitted=False,
            candidate_hash=candidate.candidate_hash,
            certificate={},
            certificate_status="infra_failure",
            primary_property=claim_spec.property,
            primary_value=None,
            not_submitted_reason=reason,
            evidence_oracle=evidence_oracle,
        )
    # Placeholder record of the run
    exec_prov = _fake_exec_prov(
        candidate=candidate, artifacts=artifacts, synthetic_harness=True
    )
    cert = _certify_one(
        claim_spec, candidate, artifacts, rel_std_max, exec_prov=exec_prov
    )
    return PilotResult(
        submitted=True,
        candidate_hash=candidate.candidate_hash,
        certificate=cert.model_dump(mode="json"),
        certificate_status=_enum_value(cert.status),
        primary_property=claim_spec.property,
        primary_value=_primary_value(artifacts, claim_spec.property),
        not_submitted_reason=None,
        evidence_oracle=evidence_oracle,
    )


# ---------------------------------------------------------------------
# Find the candidate
# ---------------------------------------------------------------------


def load_candidate_pool(path: str | Path) -> list[CandidateRecord]:
    """Load candidates from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise PilotError("candidate pool must be a JSON list of CandidateRecord objects")
    return [CandidateRecord.model_validate(d) for d in data]


def resolve_frozen_candidate(
    *,
    pool: list[CandidateRecord],
    freeze: FreezeArtifact,
    candidate_hash: str | None = None,
) -> CandidateRecord:
    """Find a sealed candidate; the default is the first one."""
    frozen = _frozen_hashes(freeze)
    rebuilt: dict[str, CandidateRecord] = {}
    for rec in pool:
        try:
            rb = build_candidate(rec.smiles, source=rec.source)
        except (ValueError, TypeError):
            continue
        rebuilt.setdefault(
            rb.candidate_hash, rb.model_copy(update={"smiles": rb.canonical_smiles})
        )
    if candidate_hash is None:
        ordered = [h for arm in freeze.arms for h in arm.candidate_hashes]
        candidate_hash = next((h for h in ordered if h in rebuilt), None)
        if candidate_hash is None:
            raise PilotError(
                "no frozen candidate could be grounded from the supplied pool (cannot "
                "resolve a candidate to submit)"
            )
    if candidate_hash not in rebuilt:
        raise PilotError(
            f"candidate {candidate_hash!r} is not in the pool, or its record does NOT hash "
            "to that frozen identity (changed record / unparseable SMILES)"
        )
    if candidate_hash not in frozen:
        raise PilotError(
            f"candidate {candidate_hash!r} is NOT in the frozen set (post-hoc selection "
            "blocked)"
        )
    return rebuilt[candidate_hash]


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


def _print_preview(pv: PilotPreview) -> None:
    print(f"  claim            : {pv.claim_property} ({pv.objective})")
    print(f"  candidate        : {pv.candidate_hash}  {pv.candidate_smiles}")
    print(f"  arena            : {pv.arena_label or '(single-arena)'}")
    print(f"  in frozen set    : {pv.candidate_in_frozen_set}")
    print(f"  frozen_content_hash: {pv.frozen_content_hash}")
    print(f"  gate authorized  : {pv.authorized}")
    print(f"  reason           : {pv.authorization_reason}")
    print(f"  WOULD SUBMIT     : {pv.would_submit}")


def _load_preview_inputs(args: argparse.Namespace):
    """Load the freeze, the approval, and the candidate."""
    artifact = load_freeze_artifact(args.freeze)
    verify_freeze_artifact(artifact, expected_hash=args.expected_hash)
    approval = None
    if args.approval:
        from .approval import load_approval

        approval = load_approval(args.approval)
    pool = load_candidate_pool(args.candidates)
    candidate = resolve_frozen_candidate(
        pool=pool, freeze=artifact, candidate_hash=args.candidate_hash
    )
    return artifact, approval, candidate


def _build_gated_oracle_from_config(
    *,
    config_path: str,
    artifact: FreezeArtifact,
    expected_hash: str | None,
    approval: ApprovalRecord | None,
    budget_cap: int,
    ledger_path: str | Path,
) -> GatedADEPTOracle:  # pragma: no cover
    """Build the checking oracle from the config."""
    import yaml

    from .oracle_adept import ADEPTOracle
    from .submission_ledger import SubmissionLedger

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    inner = ADEPTOracle.from_config(config, submission_ledger=SubmissionLedger(ledger_path))
    return GatedADEPTOracle(
        inner=inner,
        freeze_artifact=artifact,
        expected_hash=expected_hash,
        approval=approval,
        budget_cap=budget_cap,
    )


def _cli(argv: list[str] | None = None) -> int:
    """Command line: ``preview`` shows the check, and ``submit --yes`` runs the job."""
    parser = argparse.ArgumentParser(
        prog="polycosci-pilot",
        description="Gated pilot: submit ONE real MD job for a frozen candidate + certify it.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("preview", "show the gate verdict for a candidate (submits nothing)"),
        ("submit", "submit ONE real MD job (requires --yes + a signed approval)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--freeze", required=True, help="path to the freeze JSON artifact")
        p.add_argument("--candidates", required=True, help="path to a candidate-pool JSON")
        p.add_argument("--candidate-hash", default=None, help="which frozen candidate (default: first)")
        p.add_argument("--expected-hash", default=None, help="the hash you recorded before MD (recommended)")
        p.add_argument("--approval", default=None, help="path to the signed approval JSON")
        if name == "submit":
            p.add_argument("--config", required=True, help="path to the config YAML with the adept section")
            p.add_argument("--out", default=None, help="where to write the pilot result JSON")
            p.add_argument(
                "--rel-std-max",
                type=float,
                default=0.30,
                help="max κ relative std for a quality pass",
            )
            p.add_argument(
                "--ledger",
                default=None,
                help="persistent submission ledger path (default: <freeze>.pilot_ledger.jsonl); "
                "a re-run of the same approved command replays the job instead of submitting it twice",
            )
            p.add_argument("--yes", action="store_true", help="actually SUBMIT (else previews)")

    args = parser.parse_args(argv)

    try:
        artifact, approval, candidate = _load_preview_inputs(args)
    except FreezeVerificationError as exc:
        print(f"REFUSED — freeze does not verify: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, PilotError) as exc:
        print(f"cannot prepare pilot inputs: {exc}", file=sys.stderr)
        return 1

    pv = pilot_preview(
        freeze=artifact,
        expected_hash=args.expected_hash,
        approval=approval,
        candidate=candidate,
        claim_spec=_claim_spec_of(artifact),
    )

    if args.command == "preview":
        _print_preview(pv)
        return 0 if pv.would_submit else 1

    # command == "submit"
    print("About to SUBMIT a REAL MD job on the cluster for:")
    _print_preview(pv)
    if not pv.would_submit:
        print(
            "  REFUSED — the gate would deny this submission (see reason above). "
            "Nothing submitted.",
            file=sys.stderr,
        )
        return 1
    if not args.yes:
        print("  preview only — nothing submitted. Re-run with --yes to actually submit.")
        return 0

    ledger_path = args.ledger or f"{args.freeze}.pilot_ledger.jsonl"
    gated = _build_gated_oracle_from_config(  # pragma: no cover
        config_path=args.config,
        artifact=artifact,
        expected_hash=args.expected_hash,
        approval=approval,
        budget_cap=PILOT_BUDGET_DEFAULT,
        ledger_path=ledger_path,
    )
    result = run_pilot(  # pragma: no cover
        gated_oracle=gated,
        candidate=candidate,
        claim_spec=_claim_spec_of(artifact),
        rel_std_max=args.rel_std_max,
    )
    _emit_result(result, out=args.out)  # pragma: no cover
    return 0 if result.submitted else 1


def _claim_spec_of(artifact: FreezeArtifact) -> ClaimSpec:
    """The claim that was sealed."""
    claim = artifact.claim_spec
    if isinstance(claim, ClaimSpec):
        return claim
    if isinstance(claim, dict):
        return ClaimSpec.model_validate(claim)
    raise PilotError("freeze artifact does not carry a usable claim_spec")


def _emit_result(result: PilotResult, *, out: str | None) -> None:  # pragma: no cover
    print(f"  submitted        : {result.submitted}")
    print(f"  certificate      : {result.certificate_status}")
    print(f"  {result.primary_property:<16} : {result.primary_value}")
    if result.not_submitted_reason:
        print(f"  not submitted    : {result.not_submitted_reason}")
    if out:
        Path(out).write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"  wrote result -> {out}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
