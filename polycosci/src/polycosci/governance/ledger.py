"""Seals the candidates of an arm before MD."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, Field

from .contracts import (
    CandidateRecord,
    SearchProgramCard,
    StageArtifact,
)

# Fields that a candidate may have before MD
_CANDIDATE_IDENTITY_FIELDS = frozenset(
    {
        "candidate_id",
        "smiles",
        "canonical_smiles",
        "source",
        "candidate_hash",
    }
)


def canonical_hash(obj: object) -> str:
    """sha256 hash of an object written as sorted JSON."""
    encoded = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def claim_spec_canonical_hash(claim_spec: object) -> str:
    """Hash of a ``ClaimSpec``; an empty ``additional_thresholds`` is left out."""
    if hasattr(claim_spec, "model_dump"):
        payload = claim_spec.model_dump(mode="json")
        live = getattr(claim_spec, "additional_thresholds", None)
        drop_empty = type(live) is list and live == []
    else:
        payload = dict(claim_spec)
        stored = payload.get("additional_thresholds")
        drop_empty = type(stored) is list and stored == []
    if drop_empty:
        payload.pop("additional_thresholds", None)
    return canonical_hash(payload)


def ladder_canonical_hash(ladder: object) -> str:
    """Hash of a ``ClaimLadder``; the order matters."""
    if hasattr(ladder, "model_dump"):
        rungs = list(getattr(ladder, "rungs", None) or [])
        rule = getattr(ladder, "rule", None)
        params = getattr(ladder, "params", None)
    else:
        data = dict(ladder)  # type: ignore[arg-type]
        rungs = list(data.get("rungs") or [])
        rule = data.get("rule")
        params = data.get("params")
    rule_value = getattr(rule, "value", rule)
    payload = {
        "kind": "claim_ladder",
        "rungs": [claim_spec_canonical_hash(r) for r in rungs],
        "rule": str(rule_value),
        "params": params if isinstance(params, dict) else dict(params or {}),
    }
    return canonical_hash(payload)


def candidate_rationales_hash(rationales: dict[str, str]) -> str:
    """Hash of the reasons given for each candidate."""
    return canonical_hash(
        {
            "kind": "candidate_rationales",
            "rationales": {str(k): str(v) for k, v in rationales.items()},
        }
    )


class FrozenArmRecord(BaseModel):
    """The sealed candidates of one arm."""

    arm_name: str
    program_hash: str = Field(
        description="canonical_hash of the SearchProgramCard.model_dump()",
    )
    candidate_hashes: list[str] = Field(
        default_factory=list,
        description="SORTED candidate_hash values frozen for this arm",
    )
    llm_model: str
    prompt_hash: str
    eligibility_report_hash: str = Field(
        default="",
        description=(
            "report_hash of the CandidateEligibilityReport whose admissible "
            "universe this arm drew from (frozen universe manifest). It is "
            "GLOBAL — one report covers BOTH arenas — so it is the SAME for an arm's "
            "Arena A and Arena B freezes; arena distinctness comes from "
            "``arena_label``. Sealed into frozen_content_hash when non-empty; '' for "
            "a freeze with no eligibility report."
        ),
    )
    arena_label: str = Field(
        default="",
        description=(
            "The Arena value (``arena_a`` / ``arena_b``) this arm's freeze belongs "
            "to, or '' for a single-arena run. Folded into the seal so the "
            "SAME arm's two-arena freezes are ALWAYS distinct — including an "
            "EMPTY-set abort in BOTH arenas, where the candidate set + global "
            "eligibility hash cannot tell them apart."
        ),
    )
    rationales_hash: str = Field(
        default="",
        description=(
            "candidate_rationales_hash of the per-candidate rationale map "
            "({candidate_hash: free-text why-picked}) frozen with this arm, or '' "
            "when the freeze carried none. RECORDED only (the certifier never "
            "reads it); sealing it before MD shows that the reasoning was "
            "written before any result. Folded into frozen_content_hash only "
            "when non-empty. The TEXT itself is persisted server-side "
            "(frozen_card_<seal16>.json), never returned by any tool."
        ),
    )
    frozen_content_hash: str = Field(
        description=(
            "canonical_hash over {arm_name, program_hash, candidate_hashes, "
            "llm_model, prompt_hash, eligibility_report_hash?, arena_label?, "
            "rationales_hash?}; the tamper-evident seal (the optional fields "
            "folded in only when non-empty)"
        ),
    )


def freeze_arm(
    *,
    arm_name: str,
    search_program_card: SearchProgramCard,
    candidate_records: list[CandidateRecord],
    llm_model: str,
    prompt_hash: str,
    eligibility_report_hash: str = "",
    arena_label: str = "",
    candidate_rationales: dict[str, str] | None = None,
) -> FrozenArmRecord:
    """Seal the search card and the candidates of one arm."""
    program_hash = canonical_hash(search_program_card.model_dump())
    candidate_hashes = sorted(c.candidate_hash for c in candidate_records)
    rationales_hash = ""
    if candidate_rationales:
        unknown = sorted(
            k for k in candidate_rationales if k not in set(candidate_hashes)
        )
        if unknown:
            raise ValueError(
                f"candidate_rationales keys {unknown} are not candidate_hashes of "
                "this batch — a rationale must describe a candidate being frozen"
            )
        rationales_hash = candidate_rationales_hash(candidate_rationales)
    seal: dict[str, object] = {
        "arm_name": arm_name,
        "program_hash": program_hash,
        "candidate_hashes": candidate_hashes,
        "llm_model": llm_model,
        "prompt_hash": prompt_hash,
    }
    if eligibility_report_hash:
        seal["eligibility_report_hash"] = eligibility_report_hash
    if arena_label:
        seal["arena_label"] = arena_label
    if rationales_hash:
        seal["rationales_hash"] = rationales_hash
    frozen_content_hash = canonical_hash(seal)
    return FrozenArmRecord(
        arm_name=arm_name,
        program_hash=program_hash,
        candidate_hashes=candidate_hashes,
        llm_model=llm_model,
        prompt_hash=prompt_hash,
        eligibility_report_hash=eligibility_report_hash,
        arena_label=arena_label,
        rationales_hash=rationales_hash,
        frozen_content_hash=frozen_content_hash,
    )


def check_no_leakage(candidate_records: list[CandidateRecord]) -> list[str]:
    """Check that the candidates hold no measured values."""
    errors: list[str] = []
    for record in candidate_records:
        # Look at every attribute
        for attr, value in vars(record).items():
            if attr in _CANDIDATE_IDENTITY_FIELDS:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                errors.append(
                    f"candidate '{record.candidate_id}' "
                    f"(hash={record.candidate_hash}) carries unexpected "
                    f"numeric attribute '{attr}'={value!r}; pre-MD candidates "
                    f"must be SMILES + hashes only (possible property leakage)"
                )
    return errors


def verify_frozen_before_md(
    frozen_arm: FrozenArmRecord,
    stage_artifacts: list[StageArtifact],
) -> list[str]:
    """Find results of candidates that were not sealed."""
    frozen = set(frozen_arm.candidate_hashes)
    errors: list[str] = []
    for artifact in stage_artifacts:
        if artifact.candidate_hash not in frozen:
            errors.append(
                f"stage artifact for candidate_hash "
                f"'{artifact.candidate_hash}' (stage={artifact.stage.value}) "
                f"was never frozen for arm '{frozen_arm.arm_name}' — post-hoc "
                f"injection: MD ran on a candidate outside the frozen set"
            )
    return errors
