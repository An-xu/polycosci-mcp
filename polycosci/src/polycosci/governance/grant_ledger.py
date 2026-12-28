"""Keeps a list of all signed grants; each entry holds the hash of the one before."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_GENESIS = "0" * 64


class GrantLedgerError(Exception):
    """The list of grants cannot be read or was changed."""


def _entry_hash(payload: dict[str, Any]) -> str:
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def load_entries(ledger_path: str | Path) -> list[dict[str, Any]]:
    """Load all entries and check their hashes."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    prev = _GENESIS
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as exc:
            raise GrantLedgerError(
                f"{path}: line {lineno} is not valid JSON ({exc})"
            ) from exc
        if not isinstance(entry, dict):
            raise GrantLedgerError(f"{path}: line {lineno} is not an object")
        payload = {k: v for k, v in entry.items() if k != "entry_hash"}
        if entry.get("prev") != prev:
            raise GrantLedgerError(
                f"{path}: chain break at line {lineno} — prev does not match the "
                "previous entry's hash (history edited or lines reordered)"
            )
        if entry.get("entry_hash") != _entry_hash(payload):
            raise GrantLedgerError(
                f"{path}: tampered entry at line {lineno} — entry_hash does not "
                "match its payload"
            )
        prev = entry["entry_hash"]
        entries.append(entry)
    return entries


def append_grant_entry(
    ledger_path: str | Path, *, grant: Any, signed_at: str
) -> dict[str, Any]:
    """Add a grant to the list."""
    path = Path(ledger_path)
    entries = load_entries(path)
    payload: dict[str, Any] = {
        "prev": entries[-1]["entry_hash"] if entries else _GENESIS,
        "grant_content_hash": grant.grant_content_hash,
        "claim_spec_hash": getattr(grant, "claim_spec_hash", None),
        "claim_ladder_hash": getattr(grant, "claim_ladder_hash", None),
        "budget_cap": grant.budget_cap,
        "valid_until": getattr(grant, "valid_until", None),
        "approver": getattr(grant, "approver", None),
        "signed_at": signed_at,
    }
    entry = {**payload, "entry_hash": _entry_hash(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def ledger_contains(ledger_path: str | Path, grant_content_hash: str) -> bool:
    """True if the list contains this grant."""
    return any(
        e.get("grant_content_hash") == grant_content_hash
        for e in load_entries(ledger_path)
    )
