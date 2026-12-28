"""Data types shared by all parts."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------
# Shared enums
# ---------------------------------------------------------------------


class ClaimObjective(str, Enum):
    """How the primary property is compared with its target."""

    MAXIMIZE = "maximize"
    THRESHOLD = "threshold"


class ThresholdComparator(str, Enum):
    """Direction of an additional threshold."""

    AT_LEAST = "at_least"  # value must be above the threshold
    AT_MOST = "at_most"  # value must be below the threshold


class StageName(str, Enum):
    """Stages of a run."""

    APG = "APG"
    OPT = "OPT"
    FULL_VERIFIER = "FULL_VERIFIER"
    TC_FULL = "TC_FULL"
    CONFIRMATION = "CONFIRMATION"


class StageStatus(str, Enum):
    """Result of one stage."""

    SUCCESS = "success"
    FAILED = "failed"


class ExecutionStatus(str, Enum):
    """Whether the run used the requested settings."""

    CONSISTENT = "consistent"
    MISMATCH = "mismatch"
    MISSING = "missing"


class QualityStatus(str, Enum):
    """Result of the quality check."""

    PASS = "pass"
    FAIL = "fail"


class ProvenanceStatus(str, Enum):
    """Result of the provenance check."""

    CONSISTENT = "consistent"
    MISMATCH = "mismatch"
    MISSING = "missing"


class ClaimEligibility(str, Enum):
    """Whether a candidate can support a claim."""

    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"


class CertificateStatus(str, Enum):
    """Final status of a candidate."""

    HIT = "hit"
    HIT_OUT_OF_WINDOW = "hit_out_of_window"
    BOUNDARY = "boundary"
    MD_NEGATIVE = "md_negative"
    VERIFIER_ENVELOPE_FAILURE = "verifier_envelope_failure"
    NO_CLAIM = "no_claim"
    PROMISING = "promising"
    NOT_ELIGIBLE = "not_eligible"
    INFRA_FAILURE = "infra_failure"


# ---------------------------------------------------------------------
# Small value objects
# ---------------------------------------------------------------------


class HashedArtifact(BaseModel):
    """A name and a hash."""

    name: str
    hash: str


class ConstraintWindow(BaseModel):
    """Allowed range of a secondary property."""

    property: str
    low: float
    high: float
    unit: str

    def contains(self, value: float) -> bool:
        """True if the value is inside the range, limits included."""
        return self.low <= value <= self.high


class ThresholdSpec(BaseModel):
    """One additional threshold with its direction and boundary band."""

    property: str
    comparator: ThresholdComparator
    threshold: float
    boundary_band: float = Field(
        description="Symmetric band around threshold treated as 'boundary'",
    )
    unit: str


# ---------------------------------------------------------------------
# Pareto certificate
# ---------------------------------------------------------------------


class ParetoDirection(str, Enum):
    """Which direction is better."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class ParetoObjective(BaseModel):
    """One property of a Pareto front."""

    property: str
    direction: ParetoDirection


class ParetoSetMember(BaseModel):
    """One candidate and its measured values."""

    candidate_id: str
    values: dict[str, float] = Field(default_factory=dict)
    synthetic: bool = False


class ParetoPoint(BaseModel):
    """One point on the Pareto front."""

    candidate_id: str
    values: dict[str, float] = Field(default_factory=dict)


class ParetoCertificate(BaseModel):
    """The Pareto front of a sealed set."""

    set_hash: str
    objectives: list[ParetoObjective]
    n_members: int
    frontier: list[ParetoPoint] = Field(default_factory=list)
    dominated: list[str] = Field(default_factory=list)
    excluded_missing: list[str] = Field(default_factory=list)
    scope: str
    disallowed_claims: list[str] = Field(default_factory=list)
    audit_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------


class ClaimSpec(BaseModel):
    """The objective: property, target, and limits."""

    property: str = Field(description="Primary MD property, e.g. 'kappa'")
    objective: ClaimObjective
    threshold: float = Field(
        description="Target value the primary property is judged against",
    )
    boundary_band: float = Field(
        description="Symmetric band around threshold treated as 'boundary'",
    )
    unit: str
    constraints: list[ConstraintWindow] = Field(
        default_factory=list,
        description="Deterministic windows on secondary props (Tg, density)",
    )
    additional_thresholds: list[ThresholdSpec] = Field(
        default_factory=list,
        description=(
            "Co-equal directional thresholds beyond the primary, judged "
            "conjunctively (AND) with the same band semantics as the primary. "
            "Empty (default) = the single-primary-threshold behavior, unchanged."
        ),
    )
    claim_requires: list[str] = Field(
        default_factory=list,
        description=(
            "DOCUMENTATION ONLY — NOT ENFORCED. The certifier "
            "does not read this field; the conditions it would name ('full_nemd_evidence', "
            "'quality_pass', 'in_constraint_windows') are enforced UNCONDITIONALLY by the "
            "certifier regardless of what is listed here, and missing provenance is reported "
            "as MISSING whatever this list says. Writing "
            "'provenance_consistent' here does NOT force provenance consistency."
        ),
    )
    allowed_outputs: list[str] = Field(
        default_factory=list,
        description=(
            "DOCUMENTATION ONLY — NOT ENFORCED. The certifier emits "
            "whatever status the evidence warrants and does not consult this list."
        ),
    )


# ---------------------------------------------------------------------
# Ladder of targets
# ---------------------------------------------------------------------


class EscalationRule(str, Enum):
    """When the next target becomes active."""

    ADVANCE_ON_CERTIFIED_TRUE = "advance_on_certified_true"


class ClaimLadder(BaseModel):
    """A fixed, ordered list of targets."""

    rungs: list[ClaimSpec] = Field(
        description="ORDERED escalation rungs; rung 0 is the starting objective",
    )
    rule: EscalationRule = Field(
        default=EscalationRule.ADVANCE_ON_CERTIFIED_TRUE,
        description="Pre-declared deterministic escalation rule (sealed with the rungs)",
    )
    params: dict = Field(
        default_factory=dict,
        description=(
            "Rule parameters — EMPTY for the current rule but SEALED into the ladder hash"
        ),
    )

    @field_validator("rungs")
    @classmethod
    def _validate_rungs(cls, rungs: list[ClaimSpec]) -> list[ClaimSpec]:
        if not rungs:
            raise ValueError("a ClaimLadder needs at least one rung")
        first = rungs[0]
        for i in range(1, len(rungs)):
            rung = rungs[i]
            if rung.property != first.property:
                raise ValueError(
                    f"rung {i} property {rung.property!r} != rung 0 property "
                    f"{first.property!r}: all rungs escalate ONE primary property"
                )
            if rung.objective != first.objective:
                raise ValueError(
                    f"rung {i} objective {rung.objective.value!r} != rung 0 objective "
                    f"{first.objective.value!r}: the objective kind is ladder-wide"
                )
            if rung.unit != first.unit:
                raise ValueError(
                    f"rung {i} unit {rung.unit!r} != rung 0 unit {first.unit!r}: "
                    "the primary unit is ladder-wide"
                )
            if rung.threshold <= rungs[i - 1].threshold:
                raise ValueError(
                    f"rung {i} threshold {rung.threshold} must be strictly harder "
                    f"(higher) than rung {i - 1} threshold {rungs[i - 1].threshold}: "
                    "escalation is monotone by construction"
                )
        return rungs


# ---------------------------------------------------------------------
# Search card
# ---------------------------------------------------------------------


class SelectionCriterion(BaseModel):
    """Which library polymers to select."""

    substructure_smarts: list[str] = Field(default_factory=list)
    # Limits on descriptors, as given by the model
    descriptor_thresholds: dict = Field(default_factory=dict)
    gnn_uncertainty_min: float | None = None
    exclude_labeled: bool = True
    # SMARTS that must not match
    exclude_smarts: list[str] = Field(default_factory=list)

    @field_validator("substructure_smarts", "exclude_smarts", mode="before")
    @classmethod
    def _coerce_smarts(cls, v: object) -> object:
        """Turn a single SMARTS string into a list."""
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v

    @field_validator("descriptor_thresholds", mode="before")
    @classmethod
    def _coerce_thresholds(cls, v: object) -> object:
        """Turn a missing value into an empty dict."""
        if v is None:
            return {}
        return v


class CardProvenance(BaseModel):
    """The model and prompt behind a card."""

    llm_model: str
    prompt_hash: str
    output_hash: str


class SearchProgramCard(BaseModel):
    """The search that the agent proposes."""

    search_program_id: str = ""
    arm_name: str = ""
    selection_criterion: SelectionCriterion
    # Reasons given by the model
    target_region_rationale: str = ""
    why_gnn_blind: str = ""
    expected_constraint_tradeoff: str = ""
    expected_verifier_risk: str = ""
    references_or_motif_source: str = ""
    provenance: CardProvenance


# ---------------------------------------------------------------------
# Candidate
# ---------------------------------------------------------------------


class CandidateRecord(BaseModel):
    """One polymer with its canonical SMILES and hash."""

    candidate_id: str
    smiles: str
    canonical_smiles: str
    source: str = "PI1M"
    candidate_hash: str


# ---------------------------------------------------------------------
# Stage result
# ---------------------------------------------------------------------


class StageArtifact(BaseModel):
    """Result of one stage for one candidate."""

    candidate_hash: str
    stage: StageName
    status: StageStatus
    failure_label: str | None = None
    artifacts: list[HashedArtifact] = Field(default_factory=list)
    values: dict[str, float] = Field(default_factory=dict)
    value_stats: dict[str, float] = Field(default_factory=dict)
    # True for results of the demo oracle
    synthetic: bool = False


# ---------------------------------------------------------------------
# Records of scores and runs
# ---------------------------------------------------------------------


class ScoreProvenanceRecord(BaseModel):
    """How a GNN score was made."""

    candidate_hash: str
    model_ckpt_hash: str
    scaler_hash: str
    featurizer: str
    training_split: str
    pool_version: str
    fidelity_index: str
    fidelity_name: str | None = None
    prediction: dict[str, float] = Field(default_factory=dict)
    pred_hash: str
    timestamp: str | None = None


class ExecutionProvenanceRecord(BaseModel):
    """How an MD run was done."""

    candidate_hash: str
    run_id: str
    requested_charge_method: str
    realized_charge_method: str
    force_field_version: str
    lammps_version: str
    apg_version: str
    seed: int
    raw_log_hash: str
    parsed_output_hash: str
    status: ExecutionStatus


# ---------------------------------------------------------------------
# Quality check
# ---------------------------------------------------------------------


class GateDecision(BaseModel):
    """Result of the quality and provenance checks."""

    candidate_hash: str
    quality_status: QualityStatus
    quality_reason: str | None = None
    provenance_status: ProvenanceStatus
    boundary_status: str | None = None
    claim_eligibility: ClaimEligibility


# ---------------------------------------------------------------------
# Certificate
# ---------------------------------------------------------------------


class ClaimCertificate(BaseModel):
    """The final result for one candidate."""

    candidate_id: str
    claim_spec_property: str
    status: CertificateStatus
    claim: str
    supporting_artifact_hashes: list[str] = Field(default_factory=list)
    provenance_status: str
    quality_status: str
    baseline_comparison: dict | None = None
    disallowed_claims: list[str] = Field(default_factory=list)
    audit_flags: list[str] = Field(default_factory=list)
