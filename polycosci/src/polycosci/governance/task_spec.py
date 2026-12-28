"""``TaskSpec``: what the user wants from a run."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from .contracts import ClaimLadder, ClaimSpec

__all__ = [
    "CandidateSource",
    "OutputRequest",
    "TaskBudget",
    "TaskKind",
    "TaskSpec",
]


# ---------------------------------------------------------------------
# Choices
# ---------------------------------------------------------------------


class TaskKind(str, Enum):
    """Kind of task."""

    DISCOVER = "discover"
    SCREEN = "screen"
    VERIFY_CANDIDATES = "verify_candidates"
    GENERATE_CANDIDATES = "generate_candidates"
    MEASURE_CANDIDATES = "measure_candidates"


class CandidateSource(str, Enum):
    """Where the candidates come from."""

    PI1M = "pi1m"
    GENERATED = "generated"
    UPLOADED = "uploaded"


class OutputRequest(str, Enum):
    """What the user wants back."""

    RANKED_CANDIDATES = "ranked_candidates"
    MEASURED_PROPERTIES = "measured_properties"
    VERIFIER_EVIDENCE = "verifier_evidence"
    CERTIFICATES = "certificates"


_CERTIFYING_TASK_KINDS = frozenset(
    {TaskKind.DISCOVER, TaskKind.VERIFY_CANDIDATES}
)


# ---------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------


class TaskBudget(BaseModel):
    """Limits that the user asks for."""

    max_candidates: int | None = None
    max_oracle_submissions: int | None = None
    allow_crc: bool = False


# ---------------------------------------------------------------------
# TaskSpec
# ---------------------------------------------------------------------


class TaskSpec(BaseModel):
    """The task of the user."""

    task_id: str
    task_kind: TaskKind
    domain: str = "polymer"
    natural_language_goal: str = ""
    candidate_sources: list[CandidateSource] = Field(default_factory=list)
    claim_spec: ClaimSpec | None = None
    claim_ladder: ClaimLadder | None = Field(
        default=None,
        description="Governed target escalation: a certifying task may carry a sealed "
        "ClaimLadder INSTEAD of a single claim_spec (EXACTLY ONE of the two).",
    )
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)
    budget: TaskBudget = Field(default_factory=TaskBudget)
    output_requests: list[OutputRequest] = Field(default_factory=list)
    provenance_mode: str = "recorded"

    @model_validator(mode="after")
    def _certificates_require_claim_spec(self) -> TaskSpec:
        """A certificate needs an objective."""
        if self.claim_spec is not None and self.claim_ladder is not None:
            raise ValueError(
                "a TaskSpec carries EXACTLY ONE of claim_spec or claim_ladder — both "
                "is ambiguous about the objective the run certifies against"
            )
        if OutputRequest.CERTIFICATES not in self.output_requests:
            return self
        if self.claim_spec is None and self.claim_ladder is None:
            raise ValueError(
                "output_requests includes 'certificates' but claim_spec is None; "
                "a certificate requires a ClaimSpec (or a ClaimLadder) to certify "
                "against — you cannot request certificates for a non-certifying task"
            )
        if self.task_kind not in _CERTIFYING_TASK_KINDS:
            allowed = ", ".join(sorted(k.value for k in _CERTIFYING_TASK_KINDS))
            raise ValueError(
                "output_requests includes 'certificates' but task_kind "
                f"{self.task_kind.value!r} is non-certifying; use one of "
                f"{allowed} for certificates, or request measured_properties / "
                "ranked_candidates instead"
            )
        return self
