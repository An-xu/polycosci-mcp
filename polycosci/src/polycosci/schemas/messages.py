"""Data types for properties, plans, and results."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class PropertyType(str, Enum):
    """Properties that ADEPT can compute."""

    TC = "tc"  # Thermal conductivity (W/m·K), from DO_TC
    TG = "tg"  # Glass transition temperature (K), from DO_TG
    DENSITY = "density"  # Density (g/cm³), from DO_OPT
    RG = "rg"  # Radius of gyration (Å), from DO_OPT
    CP = "cp"  # Specific heat capacity, from DO_EMD
    DC = "dc"  # Dielectric constant, from DO_DC
    RI = "ri"  # Refractive index, from DO_DC
    VISC = "visc"  # Viscosity, from DO_VISC
    BULK_MOD = "bulk_modulus"  # Bulk modulus (GPa), from DO_EMD
    SHEAR_MOD = "shear_modulus"  # Shear modulus (GPa), from DO_EMD
    YOUNG_MOD = "young_modulus"  # Young's modulus (GPa), from DO_EMD
    HOMO = "homo"  # HOMO energy (eV), from DO_MONO_ELECTRONIC
    LUMO = "lumo"  # LUMO energy (eV), from DO_MONO_ELECTRONIC
    BANDGAP = "bandgap"  # Band gap (eV), from DO_MONO_ELECTRONIC


# ADEPT switch of each property
PROPERTY_TO_ADEPT_TOGGLE: dict[PropertyType, str] = {
    PropertyType.TC: "DO_TC",
    PropertyType.TG: "DO_TG",
    PropertyType.DENSITY: "DO_OPT",
    PropertyType.RG: "DO_OPT",
    PropertyType.CP: "DO_EMD",
    PropertyType.DC: "DO_DC",
    PropertyType.RI: "DO_DC",
    PropertyType.VISC: "DO_VISC",
    PropertyType.BULK_MOD: "DO_EMD",
    PropertyType.SHEAR_MOD: "DO_EMD",
    PropertyType.YOUNG_MOD: "DO_EMD",
    PropertyType.HOMO: "DO_MONO_ELECTRONIC",
    PropertyType.LUMO: "DO_MONO_ELECTRONIC",
    PropertyType.BANDGAP: "DO_MONO_ELECTRONIC",
}

# All switches of submit.sh
ALL_ADEPT_TOGGLES: tuple[str, ...] = (
    "DO_APG",
    "DO_OPT",
    "DO_TC",
    "DO_TG",
    "DO_VISC",
    "DO_DC",
    "DO_EMD",
    "DO_MONO_ELECTRONIC",
)


# Switches that need the results of another switch
ADEPT_TOGGLE_REQUIRES: dict[str, frozenset[str]] = {
    "DO_DC": frozenset({"DO_MONO_ELECTRONIC"}),
}


def _require_closure(toggles: set[str]) -> set[str]:
    """Add every switch that the given ones need."""
    closed = set(toggles)
    frontier = tuple(closed)
    while frontier:
        new: set[str] = set()
        for toggle in frontier:
            new |= ADEPT_TOGGLE_REQUIRES.get(toggle, frozenset()) - closed
        closed |= new
        frontier = tuple(new)
    return closed


def adept_toggle_dict(selected: Iterable[PropertyType | str]) -> dict[str, int]:
    """All ADEPT switches as 0 or 1 for the given properties."""
    on: set[str] = set()
    for prop in selected:
        ptype = prop if isinstance(prop, PropertyType) else PropertyType(prop)
        on.add(PROPERTY_TO_ADEPT_TOGGLE[ptype])
    on = _require_closure(on)
    if not on or (on - ADEPT_DFT_TOGGLES):
        on |= {"DO_APG", "DO_OPT"}
    return {name: (1 if name in on else 0) for name in ALL_ADEPT_TOGGLES}


# Stages that run DFT; all others run MD
ADEPT_DFT_TOGGLES: frozenset[str] = frozenset({"DO_MONO_ELECTRONIC"})


def toggle_method(toggle: str) -> str:
    """``"DFT"`` or ``"MD"`` for one switch."""
    return "DFT" if toggle in ADEPT_DFT_TOGGLES else "MD"


def property_method(prop: PropertyType | str) -> str:
    """``"DFT"`` or ``"MD"`` for one property."""
    ptype = prop if isinstance(prop, PropertyType) else PropertyType(prop)
    return toggle_method(PROPERTY_TO_ADEPT_TOGGLE[ptype])


def property_method_dependencies(prop: PropertyType | str) -> tuple[str, ...]:
    """All methods that a property needs, its own method first."""
    ptype = prop if isinstance(prop, PropertyType) else PropertyType(prop)
    own = PROPERTY_TO_ADEPT_TOGGLE[ptype]
    methods = [toggle_method(own)]
    for dep in sorted(_require_closure({own}) - {own}):
        dep_method = toggle_method(dep)
        if dep_method not in methods:
            methods.append(dep_method)
    return tuple(methods)


# The methods of every property
PROPERTY_METHOD_DEPENDENCIES: dict[PropertyType, tuple[str, ...]] = {
    prop: property_method_dependencies(prop) for prop in PropertyType
}


# ---------------------------------------------------------------------
# Stages that run
# ---------------------------------------------------------------------


def apg_stage_runs(toggles: dict[str, int]) -> bool:
    """True if the amorphous cell is built."""
    return toggles.get("DO_APG", 0) == 1


def dft_stage_runs(toggles: dict[str, int], charge_method: str) -> bool:
    """True if DFT runs, for electronic properties or for RESP charges."""
    if any(toggles.get(name, 0) == 1 for name in ADEPT_DFT_TOGGLES):
        return True
    return apg_stage_runs(toggles) and charge_method.strip().upper() == "RESP"


# Result file of each property
PROPERTY_TO_RESULT_FILE: dict[PropertyType, str] = {
    PropertyType.TC: "TC_MD.csv",
    PropertyType.TG: "TG_MD.csv",
    PropertyType.DENSITY: "RHO_MD.csv",
    PropertyType.RG: "RG_MD.csv",
    PropertyType.CP: "CP_MD.csv",
    PropertyType.DC: "DC_MD.csv",
    PropertyType.RI: "RI_MD.csv",
    PropertyType.VISC: "VISC_MD.csv",
    PropertyType.BULK_MOD: "K_MD.csv",
    PropertyType.SHEAR_MOD: "G_MD.csv",
    PropertyType.YOUNG_MOD: "E_MD.csv",
    PropertyType.HOMO: "HOMO_DFT.csv",
    PropertyType.LUMO: "LUMO_DFT.csv",
    PropertyType.BANDGAP: "BANDGAP_DFT.csv",
}


class PropertyTarget(BaseModel):
    """The target of one property."""

    property_type: PropertyType
    target_value: float
    unit: str
    direction: Literal["above", "below", "near"]
    tolerance: float | None = None  # for "near"


class TargetSpec(BaseModel):
    """The targets of a run."""

    description: str = Field(description="Original natural language description")
    target_properties: dict[str, PropertyTarget]

    @property
    def property_names(self) -> list[str]:
        return list(self.target_properties.keys())

    @property
    def required_adept_toggles(self) -> set[str]:
        """The switches that are on for these targets."""
        toggles = adept_toggle_dict(
            [t.property_type for t in self.target_properties.values()]
        )
        return {name for name, value in toggles.items() if value == 1}


class CandidatePolymer(BaseModel):
    """One polymer."""

    pid: str = Field(description="Polymer ID (e.g., PID00001)")
    smiles: str = Field(description="SMILES string with * for chain ends")
    name: str | None = None
    source: Literal["user_provided", "database", "gnn_screened", "agent_generated"] = (
        "database"
    )
    gnn_predictions: dict[str, float] | None = Field(
        default=None,
        description="Pre-screening predictions from PolyGraphMT",
    )
    metadata: dict[str, str | float | int] = Field(default_factory=dict)


class SimulationRequest(BaseModel):
    """Request for one MD run."""

    candidate: CandidatePolymer
    properties_to_compute: list[PropertyType]
    adept_toggles: dict[str, int] = Field(
        default_factory=dict,
        description="ADEPT toggle overrides (e.g., DO_TC=1, DO_TG=1)",
    )
    charge_method: Literal["RESP", "GASTEIGER"] = "GASTEIGER"
    attempt_number: int = 1
    max_attempts: int = 3


class ComputedProperty(BaseModel):
    """One computed property."""

    property_type: PropertyType
    value: float | None = None
    unit: str = ""
    std: float | None = None
    source_file: str | None = None
    quality_note: str | None = None
    quality_rating: Literal["high", "acceptable", "low", "unreliable"] | None = None
    quality_reason: Literal[
        "no_value",
        "zero_value",
        "missing_std",
        "high_rel_std",
        "within_thresholds",
    ] | None = None


class SimulationResult(BaseModel):
    """Result of one MD run."""

    candidate: CandidatePolymer
    status: Literal["success", "partial", "failed"]
    computed_properties: dict[str, ComputedProperty] = Field(default_factory=dict)
    error_log: str | None = None
    wall_time_seconds: float = 0.0
    sge_job_id: str | None = None
    run_pid: str | None = Field(
        default=None,
        description="Run-scoped PID used in ADEPT (for result recovery after restart)",
    )
    charge_method: Literal["RESP", "GASTEIGER"] | None = Field(
        default=None,
        description=(
            "Charge method requested through ADEPT/qsub for this run. "
            "The executor's actual APG script/charge must be verified "
            "from SGE stdout provenance. "
            "Preserved on failed results so that a retry uses the *same* "
            "charge method as the first attempt."
        ),
    )


class TargetComparison(BaseModel):
    """An achieved value compared with its target."""

    target: PropertyTarget
    achieved: ComputedProperty
    meets_target: bool
    delta: float = Field(description="achieved - target (positive = above target)")


class EvaluationReport(BaseModel):
    """Evaluation of one result."""

    candidate: CandidatePolymer
    simulation_result: SimulationResult
    target_comparisons: dict[str, TargetComparison] = Field(default_factory=dict)
    overall_pass: bool = False
    recommendation: Literal["accept", "retry_modify", "reject"] = "reject"
    reasoning: str = ""


class ErrorAction(BaseModel):
    """What to do after a failed run."""

    action: Literal["retry", "fix_and_retry", "escalate"]
    diagnosis: str
    suggested_fix: str | None = None
    modified_toggles: dict[str, int] | None = None
    # Charge method of the next attempt
    modified_charge_method: Literal["RESP", "GASTEIGER"] | None = None


class IterationRecord(BaseModel):
    """One iteration of a run."""

    iteration_number: int
    candidate: CandidatePolymer
    simulation_result: SimulationResult
    evaluation: EvaluationReport
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


class LLMCallRecord(BaseModel):
    """One LLM call."""

    agent_name: str
    method: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


class RunLog(BaseModel):
    """The log of a run."""

    task_id: str
    target_spec: TargetSpec
    iterations: list[IterationRecord] = Field(default_factory=list)
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
    start_time: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))
    end_time: datetime | None = None
    total_wall_time_seconds: float = 0.0

    # The best candidate
    winner_pid: str | None = None
    winner_smiles: str | None = None
    winner_score: float | None = None
    winner_properties: dict[str, float] = Field(default_factory=dict)
    winner_source: str | None = Field(
        default=None,
        description=(
            "Which plan/step produced the winner — e.g. 'screen', "
            "'optimize', or None for validate plans."
        ),
    )

    def add_iteration(self, record: IterationRecord) -> None:
        self.iterations.append(record)

    def add_llm_call(self, record: LLMCallRecord) -> None:
        self.llm_calls.append(record)

    def set_winner(
        self,
        *,
        pid: str,
        smiles: str,
        score: float,
        properties: dict[str, float],
        source: str,
    ) -> None:
        """Save the best candidate."""
        self.winner_pid = pid
        self.winner_smiles = smiles
        self.winner_score = score
        self.winner_properties = dict(properties)
        self.winner_source = source

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.llm_calls)

    @property
    def success_count(self) -> int:
        return sum(
            1 for it in self.iterations if it.simulation_result.status == "success"
        )


# ---------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------


class ObjectiveSpec(BaseModel):
    """What to optimize, with hard limits."""

    primary: str = Field(
        description="Primary property to optimize, e.g. 'tc', 'tg'"
    )
    direction: Literal["maximize", "minimize", "target"] = "maximize"
    target_value: float | None = Field(
        default=None,
        description="For direction='target', the ideal value",
    )
    hard_constraints: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="Property -> (min, max) hard bounds, e.g. {'tg': (350, 500)}",
    )

    def score(self, properties: dict[str, float]) -> float:
        """Score of a candidate, higher is better; -inf if a hard limit is broken."""
        # Check the hard limits
        for prop, (lo, hi) in self.hard_constraints.items():
            val = properties.get(prop)
            if val is None or val < lo or val > hi:
                return float("-inf")

        primary_val = properties.get(self.primary)
        if primary_val is None:
            return float("-inf")

        if self.direction == "maximize":
            return primary_val
        elif self.direction == "minimize":
            return -primary_val
        else:  # target
            if self.target_value is None:
                return 0.0
            return -abs(primary_val - self.target_value)


class StopCriteria(BaseModel):
    """When to stop a search."""

    max_md_runs: int = Field(
        default=10, ge=1, description="Maximum total MD simulations",
    )
    max_wall_hours: float = Field(
        default=48.0, ge=0.1, description="Maximum wall-clock time",
    )
    target_hit: float | None = Field(
        default=None,
        description="Stop early if primary objective >= this value",
    )


class ValidatePlan(BaseModel):
    """Run MD for the given candidates."""

    task_type: Literal["validate"] = "validate"
    description: str
    candidates: list[CandidatePolymer]
    properties: list[str] = Field(
        default_factory=lambda: ["tc", "tg"],
        description="Property keys to compute (e.g. 'tc', 'tg', 'density')",
    )

    @property
    def md_budget(self) -> int:
        return len(self.candidates)


class ScreenPlan(BaseModel):
    """Rank a pool with the GNN and run MD for the best candidates."""

    task_type: Literal["screen"] = "screen"
    description: str
    candidate_source: Literal["csv", "rnn_batch", "explicit"] = "csv"
    candidate_csv: str | None = Field(
        default=None, description="Path to a CSV with PID,SMILES columns"
    )
    explicit_candidates: list[CandidatePolymer] = Field(
        default_factory=list,
        description="When candidate_source='explicit'",
    )
    candidate_count: int = Field(
        default=100, ge=1, description="How many candidates to evaluate upstream"
    )
    gnn_prescreen: bool = True
    md_budget: int = Field(
        default=5, ge=1, description="How many to send to MD after GNN filter"
    )
    objective: ObjectiveSpec
    properties: list[str] = Field(default_factory=lambda: ["tc", "tg"])


class OptimizePlan(BaseModel):
    """Improve a given polymer over several rounds."""

    task_type: Literal["optimize"] = "optimize"
    description: str
    seed_smiles: str = Field(description="Starting polymer SMILES")
    mutation_policy: Literal["rnn_sample", "template_modify"] = "template_modify"
    batch_size: int = Field(
        default=3, ge=1, description="Candidates to evaluate per round"
    )
    objective: ObjectiveSpec
    stop: StopCriteria = Field(default_factory=StopCriteria)
    properties: list[str] = Field(default_factory=lambda: ["tc", "tg"])


# Any of the three plans
TaskPlan = ValidatePlan | ScreenPlan | OptimizePlan


class PlanPreview(BaseModel):
    """A plan with its estimated cost, shown before the run."""

    plan: TaskPlan = Field(discriminator="task_type")
    resolved_candidates: list[CandidatePolymer] = Field(default_factory=list)
    estimated_md_runs: int = 0
    estimated_wall_hours: float = 0.0
    estimated_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)
