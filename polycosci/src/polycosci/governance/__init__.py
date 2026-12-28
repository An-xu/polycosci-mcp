"""The server, its tools, and its checks."""

from __future__ import annotations

from .agent import (
    LLMClient,
    SearchStrategist,
    SearchStrategistError,
    build_prompt,
)
from .task_spec import (
    CandidateSource,
    OutputRequest,
    TaskBudget,
    TaskKind,
    TaskSpec,
)
from .adapters_local import (
    InMemoryTrainingSet,
    MockUncertaintySurrogate,
    PolyGraphMTSurrogate,
    RDKitStructureMatcher,
    build_candidate,
)
from .arms import (
    Arm,
    DiversityArm,
    GNNGreedyArm,
    RandomControlArm,
    UncertaintyArm,
)
from .certifier import (
    DECLARED_MD_FIDELITY,
    SCOPE_CLAUSE,
    STANDARD_DISALLOWED_CLAIMS,
    certify,
)
from .contracts import (
    CandidateRecord,
    CardProvenance,
    CertificateStatus,
    ClaimCertificate,
    ClaimEligibility,
    ClaimObjective,
    ClaimSpec,
    ConstraintWindow,
    ExecutionProvenanceRecord,
    ExecutionStatus,
    GateDecision,
    HashedArtifact,
    ProvenanceStatus,
    QualityStatus,
    ScoreProvenanceRecord,
    SearchProgramCard,
    SelectionCriterion,
    StageArtifact,
    StageName,
    StageStatus,
    ThresholdComparator,
    ThresholdSpec,
    ParetoCertificate,
    ParetoDirection,
    ParetoObjective,
    ParetoPoint,
    ParetoSetMember,
)
from .pareto import (
    certify_pareto_frontier,
    pareto_set_seal,
)
from .gate import (
    evaluate_gate,
)
from .ledger import (
    FrozenArmRecord,
    check_no_leakage,
    freeze_arm,
    verify_frozen_before_md,
)
from .llm_cli import (
    ClaudeCLIClient,
    CodexCLIClient,
    LLMCLIError,
    build_cli_client,
    default_cli_config,
)
from .provenance import (
    assert_md_fidelity,
    canonical_hash,
    record_execution_provenance,
    record_score_provenance,
    verify_candidate_linkage,
)
from .run_store import (
    RunRecord,
    append_event,
    default_runs_root,
    latest_run,
    list_runs,
    load_run,
    new_run_id,
    save_run,
)
from .resolver import (
    StructureMatcher,
    Surrogate,
    TrainingSet,
    resolve,
)
from .oracle_adept import ADEPTOracle
from .oracle_stub import STUB_INPUT_SOURCE, StubOracle
from .generation import (
    GENERATION_SOURCE,
    GeneratorClient,
    POLYMERIZATION_POINTS,
    PolymerGenerator,
    generate,
)
from .tournament import (
    ArmResult,
    BASELINE_LLM_MODEL,
    Oracle,
    run_arm,
    run_tournament,
)
from .universe import (
    DEFAULT_POOL_FILENAME,
    default_pool_path,
    load_universe,
    load_universe_from_csv,
)

__all__ = [
    # certifier
    "certify",
    "DECLARED_MD_FIDELITY",
    "SCOPE_CLAUSE",
    "STANDARD_DISALLOWED_CLAIMS",
    # enums
    "ClaimObjective",
    "StageName",
    "StageStatus",
    "ExecutionStatus",
    "QualityStatus",
    "ProvenanceStatus",
    "ClaimEligibility",
    "CertificateStatus",
    "ThresholdComparator",
    # value objects
    "HashedArtifact",
    "ConstraintWindow",
    "ThresholdSpec",
    # contracts
    "ClaimSpec",
    "SelectionCriterion",
    "CardProvenance",
    "SearchProgramCard",
    "CandidateRecord",
    "StageArtifact",
    "ScoreProvenanceRecord",
    "ExecutionProvenanceRecord",
    "GateDecision",
    "ClaimCertificate",
    # Pareto certificate
    "ParetoDirection",
    "ParetoObjective",
    "ParetoSetMember",
    "ParetoPoint",
    "ParetoCertificate",
    "certify_pareto_frontier",
    "pareto_set_seal",
    # provenance
    "canonical_hash",
    "record_score_provenance",
    "assert_md_fidelity",
    "record_execution_provenance",
    "verify_candidate_linkage",
    # sealing
    "FrozenArmRecord",
    "freeze_arm",
    "check_no_leakage",
    "verify_frozen_before_md",
    # resolver
    "resolve",
    "StructureMatcher",
    "Surrogate",
    "TrainingSet",
    "RDKitStructureMatcher",
    "PolyGraphMTSurrogate",
    "MockUncertaintySurrogate",
    "InMemoryTrainingSet",
    "build_candidate",
    "load_universe",
    "load_universe_from_csv",
    "default_pool_path",
    "DEFAULT_POOL_FILENAME",
    # agent
    "LLMClient",
    "SearchStrategist",
    "SearchStrategistError",
    "build_prompt",
    # TaskSpec
    "TaskSpec",
    "TaskKind",
    "TaskBudget",
    "CandidateSource",
    "OutputRequest",
    # arms and harness
    "Arm",
    "GNNGreedyArm",
    "UncertaintyArm",
    "DiversityArm",
    "RandomControlArm",
    "evaluate_gate",
    "Oracle",
    "ADEPTOracle",
    "StubOracle",
    "STUB_INPUT_SOURCE",
    "ArmResult",
    "run_arm",
    "run_tournament",
    "BASELINE_LLM_MODEL",
    # generation
    "generate",
    "PolymerGenerator",
    "GeneratorClient",
    "GENERATION_SOURCE",
    "POLYMERIZATION_POINTS",
    # run files
    "RunRecord",
    "save_run",
    "load_run",
    "list_runs",
    "latest_run",
    "new_run_id",
    "append_event",
    "default_runs_root",
    # LLM command lines
    "CodexCLIClient",
    "ClaudeCLIClient",
    "build_cli_client",
    "default_cli_config",
    "LLMCLIError",
]
