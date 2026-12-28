"""The one place where MD jobs are submitted."""
from __future__ import annotations

import logging
from typing import Any, Callable

from .contracts import CandidateRecord
from .submission_ledger import is_valid_job_id

logger = logging.getLogger(__name__)

__all__ = [
    "SubmissionChokepointInvalidJobId",
    "SubmissionChokepointRefused",
    "execute_real_submit",
]


class SubmissionChokepointRefused(RuntimeError):
    """The check refused the candidate; nothing was submitted."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class SubmissionChokepointInvalidJobId(RuntimeError):
    """The cluster returned no valid job ID."""


def _refund_best_effort(refund: Callable[[], None] | None) -> None:
    """Call the refund function and ignore its errors."""
    if refund is None:
        return
    try:
        refund()
    except Exception:  # noqa: BLE001
        logger.exception("submission chokepoint: refund hook failed (best-effort)")


def execute_real_submit(
    *,
    qsub: Callable[[], object],
    candidate: CandidateRecord,
    admission: Callable[[CandidateRecord], Any] | None = None,
    reserve: Callable[[], None] | None = None,
    refund: Callable[[], None] | None = None,
) -> str:
    """Submit one MD job: check the candidate, count the job in the budget, and run ``qsub``."""
    if admission is not None:
        verdict = admission(candidate)
        if not getattr(verdict, "admissible", False):
            reason = getattr(verdict, "reason", None) or "admission_refused"
            raise SubmissionChokepointRefused(str(reason))
    if reserve is not None:
        reserve()
    try:
        job_id = qsub()
    except Exception:
        _refund_best_effort(refund)
        raise
    if not is_valid_job_id(job_id):
        _refund_best_effort(refund)
        raise SubmissionChokepointInvalidJobId(
            f"submit returned a non-job-id {job_id!r} — nothing queued"
        )
    return str(job_id)
