"""Keeps raw measurements and certification apart: a polymer can be used for one of them."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

_RAW_KEY = "raw_measurement"
_RAW_PENDING_KEY = "raw_measurement_pending"
_FROZEN_KEY = "governed_freeze"

_T = TypeVar("_T")


class AdeptLaneLedgerError(RuntimeError):
    """The ledger cannot be read."""


class AdeptLaneLedger:
    """JSON file with the polymers of each use."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._cache = self._load()

    @property
    def path(self) -> Path:
        return self._path

    def raw_keys(self) -> set[str]:
        return set(self._cache[_RAW_KEY])

    def pending_raw_keys(self) -> set[str]:
        return set(self._cache[_RAW_PENDING_KEY])

    def frozen_keys(self) -> set[str]:
        return set(self._cache[_FROZEN_KEY])

    def has_raw(self, key: str) -> bool:
        return key in self._cache[_RAW_KEY] or key in self._cache[_RAW_PENDING_KEY]

    def has_frozen(self, key: str) -> bool:
        return key in self._cache[_FROZEN_KEY]

    def mark_raw(self, keys: set[str]) -> None:
        self._mark_add_discard(_RAW_KEY, keys, discard_lane=_RAW_PENDING_KEY)

    def mark_raw_pending(self, keys: set[str]) -> None:
        self._mark_add_discard(_RAW_PENDING_KEY, keys)

    def clear_raw_pending(self, keys: set[str]) -> None:
        self._mark_add_discard(_RAW_PENDING_KEY, set(), discard_keys=keys)

    def mark_frozen(self, keys: set[str]) -> None:
        self._mark(_FROZEN_KEY, keys)

    def reserve_raw_pending(self, keys: set[str]) -> bool:
        """Reserve polymers for raw measurement, if none is reserved for certification."""
        cleaned = _clean_key_set(keys)
        if not cleaned:
            return True

        def _txn(merged: dict[str, set[str]]) -> tuple[bool, bool]:
            if cleaned & merged[_FROZEN_KEY]:
                return (False, False)  # already reserved for certification
            merged[_RAW_PENDING_KEY] |= cleaned
            return (True, True)

        return self._with_lock(_txn)

    def reserve_frozen(self, keys: set[str]) -> bool:
        """Reserve polymers for certification, if none is reserved for raw measurement."""
        cleaned = _clean_key_set(keys)
        if not cleaned:
            return True

        def _txn(merged: dict[str, set[str]]) -> tuple[bool, bool]:
            if cleaned & (merged[_RAW_KEY] | merged[_RAW_PENDING_KEY]):
                return (False, False)  # already reserved for raw measurement
            merged[_FROZEN_KEY] |= cleaned
            return (True, True)

        return self._with_lock(_txn)

    def _load(self) -> dict[str, set[str]]:
        if not self._path.exists():
            return _empty_cache()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise AdeptLaneLedgerError(
                f"ADEPT lane ledger {self._path} is unreadable; refusing to continue"
            ) from exc
        if not isinstance(raw, dict):
            raise AdeptLaneLedgerError(
                f"ADEPT lane ledger {self._path} is not a JSON object; refusing to continue"
            )
        if raw.get("version") != 1:
            raise AdeptLaneLedgerError(
                f"ADEPT lane ledger {self._path} has invalid version; refusing to continue"
            )
        missing = {
            key for key in (_RAW_KEY, _RAW_PENDING_KEY, _FROZEN_KEY) if key not in raw
        }
        if missing:
            raise AdeptLaneLedgerError(
                f"ADEPT lane ledger {self._path} is missing {sorted(missing)}; "
                "refusing to continue"
            )
        return {
            _RAW_KEY: _parse_key_set(raw[_RAW_KEY], key=_RAW_KEY, path=self._path),
            _RAW_PENDING_KEY: _parse_key_set(
                raw[_RAW_PENDING_KEY], key=_RAW_PENDING_KEY, path=self._path
            ),
            _FROZEN_KEY: _parse_key_set(
                raw[_FROZEN_KEY], key=_FROZEN_KEY, path=self._path
            ),
        }

    def _mark(self, lane: str, keys: set[str]) -> None:
        self._mark_add_discard(lane, keys)

    def _mark_add_discard(
        self,
        lane: str,
        keys: set[str],
        *,
        discard_lane: str | None = None,
        discard_keys: set[str] | None = None,
    ) -> None:
        cleaned = _clean_key_set(keys)
        cleaned_discards = _clean_key_set(discard_keys or set())
        if not cleaned and not cleaned_discards:
            return

        def _txn(merged: dict[str, set[str]]) -> tuple[bool, None]:
            merged[lane].update(cleaned)
            if discard_lane is not None:
                merged[discard_lane].difference_update(cleaned)
            if cleaned_discards:
                merged[lane].difference_update(cleaned_discards)
            return (True, None)

        self._with_lock(_txn)

    def _with_lock(self, txn: Callable[[dict[str, set[str]]], tuple[bool, _T]]) -> _T:
        """Change the file under a lock."""
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+") as lock:  # lock file
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                merged = self._load()  # read again under the lock
                commit, result = txn(merged)
                if commit:
                    self._write(merged)
                    self._cache = merged
                return result
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _write(self, merged: dict[str, set[str]]) -> None:
        payload = {
            "version": 1,
            _RAW_KEY: sorted(merged[_RAW_KEY]),
            _RAW_PENDING_KEY: sorted(merged[_RAW_PENDING_KEY]),
            _FROZEN_KEY: sorted(merged[_FROZEN_KEY]),
        }
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._path)


def _empty_cache() -> dict[str, set[str]]:
    return {_RAW_KEY: set(), _RAW_PENDING_KEY: set(), _FROZEN_KEY: set()}


def _parse_key_set(value: object, *, key: str, path: Path) -> set[str]:
    if not isinstance(value, (list, tuple, set)):
        raise AdeptLaneLedgerError(
            f"ADEPT lane ledger {path} has invalid {key!r}; refusing to continue"
        )
    out: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise AdeptLaneLedgerError(
                f"ADEPT lane ledger {path} has invalid {key!r} entry; "
                "refusing to continue"
            )
        out.add(item.strip())
    return out


def _clean_key_set(value: object) -> set[str]:
    if isinstance(value, set):
        items = value
    elif isinstance(value, (list, tuple)):
        items = set(value)
    else:
        return set()
    return {item.strip() for item in items if isinstance(item, str) and item.strip()}
