"""Checks before an MD job: sealed candidates, a signed approval, and a budget."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .freeze import (
    FreezeArtifact,
    FreezeVerificationError,
    verify_freeze_artifact,
)


class MDSubmissionDenied(Exception):
    """The MD job is not allowed."""


class ApprovalRecord(BaseModel):
    """The signed approval of one freeze."""

    approved: bool = Field(
        description="True iff a human explicitly approved this exact freeze",
    )
    frozen_content_hash: str = Field(
        description=(
            "The freeze artifact frozen_content_hash this approval is bound to; "
            "must equal the artifact's own hash for the approval to apply"
        ),
    )
    approver: str = Field(
        description="Who approved (identity for the provenance record)",
    )
    note: str | None = Field(
        default=None,
        description="Optional free-text note (e.g. review summary)",
    )
    timestamp: str | None = Field(
        default=None,
        description="Optional ISO-8601 timestamp of the approval (informational)",
    )


class Authorization(BaseModel):
    """Result of the checks."""

    authorized: bool = Field(
        description="True iff freeze_verified AND approval_bound AND budget_ok",
    )
    freeze_verified: bool = Field(
        description=(
            "Gate 1: a FreezeArtifact was supplied AND verified against the "
            "hash that was recorded before MD (expected_hash)"
        ),
    )
    approval_bound: bool = Field(
        description=(
            "Gate 2: an ApprovalRecord was supplied, approved=True, and its "
            "frozen_content_hash matches the artifact's (bound to THAT freeze)"
        ),
    )
    budget_ok: bool = Field(
        description="Gate 3: budget_used + n_requested <= budget_cap (inclusive)",
    )
    frozen_content_hash: str | None = Field(
        default=None,
        description=(
            "The freeze artifact's frozen_content_hash this decision is bound to "
            "(None when no artifact was supplied, which is refused)"
        ),
    )
    reason: str = Field(
        description="Human-readable explanation naming the real passing/failing state",
    )

    def raise_for_denial(self) -> Authorization:
        """Raise ``MDSubmissionDenied`` if the job is not allowed."""
        if not self.authorized:
            raise MDSubmissionDenied(self.reason)
        return self


def _check_freeze(
    freeze_artifact: FreezeArtifact | None,
    expected_hash: str | None,
) -> tuple[bool, str]:
    """Check 1: the freeze is valid."""
    if freeze_artifact is None:
        return False, "freeze gate: no FreezeArtifact supplied"
    if expected_hash is None:
        return (
            False,
            "freeze gate: no expected_hash supplied — cannot "
            "prove this is the set that was frozen before MD",
        )
    try:
        verify_freeze_artifact(freeze_artifact, expected_hash=expected_hash)
    except FreezeVerificationError as exc:
        return False, f"freeze gate: freeze artifact NOT verified — {exc}"
    except Exception as exc:  # noqa: BLE001
        return (
            False,
            "freeze gate: verification errored, cannot prove the set is frozen "
            f"— {type(exc).__name__}: {exc}",
        )
    return True, "freeze gate: freeze artifact verified against the expected hash"


def _check_approval(
    approval: ApprovalRecord | None,
    freeze_artifact: FreezeArtifact | None,
) -> tuple[bool, str]:
    """Check 2: the approval belongs to this freeze."""
    if approval is None:
        return False, "approval gate: no ApprovalRecord supplied"
    if freeze_artifact is None:
        return (
            False,
            "approval gate: no FreezeArtifact to bind the approval to",
        )
    if not approval.approved:
        return (
            False,
            f"approval gate: approval.approved is False (approver "
            f"{approval.approver!r} did not approve)",
        )
    if approval.frozen_content_hash != freeze_artifact.frozen_content_hash:
        return (
            False,
            "approval gate: approval is bound to frozen_content_hash "
            f"{approval.frozen_content_hash!r} but the artifact's is "
            f"{freeze_artifact.frozen_content_hash!r} — the approval does NOT "
            "match this freeze (a swapped/edited freeze or a reused approval)",
        )
    return (
        True,
        "approval gate: approved=True and bound to this exact freeze",
    )


def _check_budget(
    budget_used: int,
    budget_cap: int,
    n_requested: int,
) -> tuple[bool, str]:
    """Check 3: the budget is not used up."""
    for _name, _val in (
        ("budget_used", budget_used),
        ("budget_cap", budget_cap),
        ("n_requested", n_requested),
    ):
        if not isinstance(_val, int) or isinstance(_val, bool):
            return (
                False,
                f"budget gate: {_name} must be an int, got {_val!r}",
            )
    if budget_used < 0:
        return (
            False,
            f"budget gate: budget_used must be >= 0, got {budget_used}",
        )
    if budget_cap < 0:
        return (
            False,
            f"budget gate: budget_cap must be >= 0, got {budget_cap}",
        )
    if n_requested < 1:
        return (
            False,
            f"budget gate: n_requested must be >= 1 (a real submission), got "
            f"{n_requested}",
        )
    projected = budget_used + n_requested
    if projected <= budget_cap:
        return (
            True,
            f"budget gate: {budget_used} used + {n_requested} requested = "
            f"{projected} <= cap {budget_cap}",
        )
    return (
        False,
        f"budget gate: {budget_used} used + {n_requested} requested = "
        f"{projected} EXCEEDS cap {budget_cap}",
    )


def authorize_md_run(
    *,
    freeze_artifact: FreezeArtifact | None,
    expected_hash: str | None,
    approval: ApprovalRecord | None,
    budget_used: int,
    budget_cap: int,
    n_requested: int,
) -> Authorization:
    """Run the three checks."""
    freeze_verified, freeze_reason = _check_freeze(freeze_artifact, expected_hash)
    approval_bound, approval_reason = _check_approval(approval, freeze_artifact)
    budget_ok, budget_reason = _check_budget(
        budget_used, budget_cap, n_requested
    )

    authorized = freeze_verified and approval_bound and budget_ok
    bound_hash = (
        freeze_artifact.frozen_content_hash
        if freeze_artifact is not None
        else None
    )

    if authorized:
        reason = (
            "AUTHORIZED: all three pre-submission gates passed "
            f"[{freeze_reason}; {approval_reason}; {budget_reason}]"
        )
    else:
        failed = [
            r
            for ok, r in (
                (freeze_verified, freeze_reason),
                (approval_bound, approval_reason),
                (budget_ok, budget_reason),
            )
            if not ok
        ]
        reason = "DENIED: " + "; ".join(failed)

    return Authorization(
        authorized=authorized,
        freeze_verified=freeze_verified,
        approval_bound=approval_bound,
        budget_ok=budget_ok,
        frozen_content_hash=bound_hash,
        reason=reason,
    )


def authorize_md_run_strict(
    *,
    freeze_artifact: FreezeArtifact | None,
    expected_hash: str | None,
    approval: ApprovalRecord | None,
    budget_used: int,
    budget_cap: int,
    n_requested: int,
) -> Authorization:
    """Run the checks and raise an error if one fails."""
    return authorize_md_run(
        freeze_artifact=freeze_artifact,
        expected_hash=expected_hash,
        approval=approval,
        budget_used=budget_used,
        budget_cap=budget_cap,
        n_requested=n_requested,
    ).raise_for_denial()
