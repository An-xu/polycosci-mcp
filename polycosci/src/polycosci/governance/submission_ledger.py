"""Keeps the job ID of every submission in a JSON file, so that a restart submits nothing twice."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["SubmissionLedger", "is_valid_job_id", "raw_submission_key", "submission_key"]


def is_valid_job_id(job_id: object) -> bool:
    """True if ``job_id`` is a real job ID."""
    return isinstance(job_id, str) and bool(job_id.strip())


def submission_key(candidate_hash: str, toggles: dict[str, int]) -> str:
    """Key of a submission: the candidate and the stages to run."""

    payload = "|".join(str(part) for part in (candidate_hash, tuple(sorted(toggles.items()))))
    return "fp-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def raw_submission_key(
    candidate_hash: str,
    toggles: dict[str, int],
    *,
    charge_method: str,
) -> str:
    """Key of a raw measurement submission."""

    payload = "|".join(
        str(part)
        for part in (
            "raw_adept",
            candidate_hash,
            tuple(sorted(toggles.items())),
            ("charge_method", charge_method.strip().upper()),
        )
    )
    return "fp-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class SubmissionLedger:
    """A JSON file that maps each submission key to its job ID."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._cache: dict[str, str | dict[str, object]] = self._load()

    def _load(self) -> dict[str, str | dict[str, object]]:
        """Read the file; a missing or broken file counts as empty."""
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("submission ledger %s unreadable; starting empty: %s", self._path, exc)
            return {}
        if not isinstance(raw, dict):
            logger.warning("submission ledger %s is not a JSON object; ignoring", self._path)
            return {}
        out: dict[str, str | dict[str, object]] = {}
        for key, value in raw.items():
            if not isinstance(key, str):
                continue
            if is_valid_job_id(value):
                out[key] = value
                continue
            if not isinstance(value, dict):
                continue
            job_id = value.get("job_id")
            if not is_valid_job_id(job_id):
                continue
            record: dict[str, object] = {"job_id": job_id}
            run_pid = value.get("run_pid")
            if is_valid_job_id(run_pid):
                record["run_pid"] = run_pid
            attempts = value.get("attempts")
            if isinstance(attempts, int) and not isinstance(attempts, bool) and attempts >= 0:
                record["attempts"] = attempts
            out[key] = record
        return out

    def get(self, key: str) -> str | None:
        """The job ID of a submission, or ``None``."""
        value = self._cache.get(key)
        if is_valid_job_id(value):
            return value
        if isinstance(value, dict) and is_valid_job_id(value.get("job_id")):
            return value["job_id"]
        return None

    def get_raw_submission(self, key: str) -> tuple[str, str | None] | None:
        """The ``(job_id, run_pid)`` of a raw measurement submission."""
        value = self._cache.get(key)
        if is_valid_job_id(value):
            return value, None
        if not isinstance(value, dict):
            return None
        job_id = value.get("job_id")
        if not is_valid_job_id(job_id):
            return None
        run_pid = value.get("run_pid")
        return job_id, run_pid if is_valid_job_id(run_pid) else None

    def genuine_submits(self, key: str) -> int:
        """Number of submissions saved for ``key``."""
        value = self._cache.get(key)
        if isinstance(value, dict):
            attempts = value.get("attempts")
            if isinstance(attempts, int) and not isinstance(attempts, bool) and attempts >= 0:
                return attempts
        return 0

    def set_genuine_submits(self, key: str, attempts: int) -> None:
        """Save the number of submissions for ``key``."""
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise ValueError(
                f"genuine-submit count must be a non-bool int >= 0, got {attempts!r} for key {key!r}"
            )
        merged = self._load()
        existing = merged.get(key)
        if is_valid_job_id(existing):
            record: dict[str, object] = {"job_id": existing, "attempts": attempts}
        elif isinstance(existing, dict) and is_valid_job_id(existing.get("job_id")):
            record = {"job_id": existing["job_id"], "attempts": attempts}
            if is_valid_job_id(existing.get("run_pid")):
                record["run_pid"] = existing["run_pid"]
        else:
            raise ValueError(
                f"refusing to record a genuine-submit count for key {key!r} with no real job id: "
                "the count annotates a genuine submission (never a placeholder)"
            )
        self._put_value(key, record)

    def put(self, key: str, job_id: str, *, run_pid: str | None = None) -> None:
        """Save the job ID of a submission."""
        if not is_valid_job_id(job_id):
            raise ValueError(
                f"refusing to record non-job-id value {job_id!r} for key {key!r}: "
                "the submission ledger stores only real wrapper.submit job ids "
                "(never a blank/fabricated placeholder)"
            )
        if run_pid is not None and not is_valid_job_id(run_pid):
            raise ValueError(
                f"refusing to record blank run_pid {run_pid!r} for key {key!r}"
            )
        if run_pid is None:
            self._put_value(key, job_id)
        else:
            self._put_value(key, {"job_id": job_id, "run_pid": run_pid})

    def put_raw_submission(
        self,
        key: str,
        job_id: str,
        *,
        run_pid: str | None = None,
    ) -> None:
        """Save a raw measurement submission."""
        if not is_valid_job_id(job_id):
            raise ValueError(
                f"refusing to record non-job-id value {job_id!r} for key {key!r}: "
                "raw submission entries still require a real wrapper.submit job id"
            )
        if run_pid is not None and not is_valid_job_id(run_pid):
            raise ValueError(
                f"refusing to record blank run_pid {run_pid!r} for key {key!r}"
            )
        record = {"job_id": job_id}
        if run_pid is not None:
            record["run_pid"] = run_pid
        self._put_value(key, record)

    def delete(self, key: str) -> None:
        """Remove a submission."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        merged = self._load()
        if key not in merged:
            self._cache = merged
            return
        del merged[key]
        self._cache = merged
        payload = json.dumps(merged, indent=2, sort_keys=True)
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._path)

    def _put_value(self, key: str, value: str | dict[str, object]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Add the new entry to what is in the file now
        merged = self._load()
        merged[key] = value
        self._cache = merged
        payload = json.dumps(merged, indent=2, sort_keys=True)
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._path)
