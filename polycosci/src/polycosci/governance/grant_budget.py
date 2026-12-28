"""Counts the MD jobs of each grant in a file, so that the limit holds after a restart."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path


# Count that is returned for a broken file
_BUDGET_FULL_ON_CORRUPT = 10**18


class _CorruptLedger(Exception):
    """The budget file cannot be read."""


class GrantBudgetLedger:
    """JSON file with the used jobs of each grant."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def _coerce_entry(value: object) -> dict[str, object]:
        """Turn a saved value into ``{"used", "charged"}``."""
        # A plain number
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 0:
                raise _CorruptLedger("negative legacy count")
            return {"used": value, "charged": []}
        # {"used": number, "charged": [hashes]}
        if not isinstance(value, dict):
            raise _CorruptLedger("grant entry is neither an int nor an object")
        used = value.get("used")
        if not (isinstance(used, int) and not isinstance(used, bool) and used >= 0):
            raise _CorruptLedger("grant entry has a malformed 'used' count")
        charged = value.get("charged", [])
        if not isinstance(charged, list) or any(not isinstance(h, str) for h in charged):
            raise _CorruptLedger("grant entry has a malformed 'charged' list")
        return {"used": used, "charged": list(charged)}

    def _read(self) -> dict[str, dict[str, object]]:
        """Read all entries."""
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise _CorruptLedger(f"budget ledger {self._path} is unparseable: {exc}") from exc
        if not isinstance(raw, dict):
            raise _CorruptLedger(f"budget ledger {self._path} is not a JSON object")
        out: dict[str, dict[str, object]] = {}
        for k, v in raw.items():
            if not isinstance(k, str):
                raise _CorruptLedger(f"budget ledger {self._path} has a non-str grant id {k!r}")
            try:
                out[k] = self._coerce_entry(v)
            except _CorruptLedger as exc:
                raise _CorruptLedger(
                    f"budget ledger {self._path} has a malformed entry for {k!r}: {exc}"
                ) from exc
        return out

    def _write_atomic(self, entries: dict[str, dict[str, object]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(entries, indent=2, sort_keys=True)
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._path)

    def try_reserve(
        self, grant_id: str, budget_cap: int, candidate_hash: str | None = None
    ) -> bool:
        """Take one job from the budget if the limit is not reached."""
        if not isinstance(grant_id, str) or not grant_id:
            return False
        if isinstance(budget_cap, bool) or not isinstance(budget_cap, int) or budget_cap <= 0:
            return False
        keyed = isinstance(candidate_hash, str) and bool(candidate_hash)
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+") as lock:  # lock file
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                try:
                    entries = self._read()
                except _CorruptLedger:
                    return False  # broken file
                entry = entries.get(grant_id, {"used": 0, "charged": []})
                used = int(entry["used"])
                charged: list[str] = list(entry["charged"])  # type: ignore[arg-type]
                # This candidate already has a job
                if keyed and candidate_hash in charged:
                    return True
                if used >= budget_cap:
                    return False
                entry = {"used": used + 1, "charged": charged + ([candidate_hash] if keyed else [])}
                entries[grant_id] = entry
                self._write_atomic(entries)
                return True
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def is_charged(self, grant_id: str, candidate_hash: str) -> bool:
        """True if this candidate already has a job."""
        if not isinstance(grant_id, str) or not grant_id:
            return False
        if not isinstance(candidate_hash, str) or not candidate_hash:
            return False
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+") as lock:  # lock file
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                try:
                    entries = self._read()
                except _CorruptLedger:
                    return False
                entry = entries.get(grant_id)
                if not isinstance(entry, dict):
                    return False
                charged = entry.get("charged", [])
                return isinstance(charged, list) and candidate_hash in charged
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def release(self, grant_id: str, candidate_hash: str) -> bool:
        """Give the job of a candidate back."""
        if not isinstance(grant_id, str) or not grant_id:
            return False
        if not isinstance(candidate_hash, str) or not candidate_hash:
            return False
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+") as lock:  # lock file
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                try:
                    entries = self._read()
                except _CorruptLedger:
                    return False  # broken file
                entry = entries.get(grant_id)
                if entry is None:
                    return False
                charged: list[str] = list(entry["charged"])  # type: ignore[arg-type]
                if candidate_hash not in charged:
                    return False  # nothing to give back
                charged.remove(candidate_hash)
                used = max(0, int(entry["used"]) - 1)
                entries[grant_id] = {"used": used, "charged": charged}
                self._write_atomic(entries)
                return True
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def count(self, grant_id: str) -> int:
        """Number of jobs used under a grant."""
        if not isinstance(grant_id, str) or not grant_id:
            return 0
        try:
            entry = self._read().get(grant_id)
        except _CorruptLedger:
            return _BUDGET_FULL_ON_CORRUPT
        return int(entry["used"]) if entry is not None else 0
