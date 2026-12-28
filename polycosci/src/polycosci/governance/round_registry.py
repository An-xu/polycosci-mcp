"""Saves the rounds, so that the server can continue after a restart."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from .contracts import CandidateRecord, ClaimSpec, ExecutionProvenanceRecord, StageArtifact

__all__ = ["RoundRegistry"]

# One loaded round: objective, candidates, results, and run records
RoundData = tuple[
    ClaimSpec,
    list[CandidateRecord],
    dict[str, list[StageArtifact]],
    dict[str, ExecutionProvenanceRecord],
]


class RoundRegistry:
    """JSON file with the seals and the rounds."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> tuple[set[str], dict[str, RoundData]]:
        """Load the seals and the rounds; a broken file counts as empty."""
        if not self._path.exists():
            return set(), {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return set(), {}
        if not isinstance(raw, dict):
            return set(), {}
        issued = {h for h in raw.get("issued_freezes", []) if isinstance(h, str) and h}
        rounds: dict[str, RoundData] = {}
        raw_rounds = raw.get("rounds", {})
        if isinstance(raw_rounds, dict):
            for seal, entry in raw_rounds.items():
                if not isinstance(seal, str) or not isinstance(entry, dict):
                    continue
                try:
                    claim_spec = ClaimSpec.model_validate(entry["claim_spec"])
                    authorized = [
                        CandidateRecord.model_validate(c) for c in entry["authorized"]
                    ]
                    collected = {
                        str(h): [StageArtifact.model_validate(s) for s in stages]
                        for h, stages in (entry.get("collected", {}) or {}).items()
                    }
                    # How each candidate was run
                    exec_provs = {
                        str(h): ExecutionProvenanceRecord.model_validate(rec)
                        for h, rec in (entry.get("exec_provs", {}) or {}).items()
                    }
                except Exception:  # noqa: BLE001
                    continue
                rounds[seal] = (claim_spec, authorized, collected, exec_provs)
        return issued, rounds

    def load_rung_ledger(self) -> list[tuple[str, int, bool]]:
        """Load the history of certified rounds."""
        if not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return []
        entries = raw.get("rung_ledger") if isinstance(raw, dict) else None
        if not isinstance(entries, list):
            return []
        ledger: list[tuple[str, int, bool]] = []
        for entry in entries:
            if (
                not isinstance(entry, (list, tuple))
                or len(entry) != 3
                or not isinstance(entry[0], str)
                or not entry[0]
                or isinstance(entry[1], bool)
                or not isinstance(entry[1], int)
                or entry[1] < 0
                or not isinstance(entry[2], bool)
            ):
                return []  # broken entry
            ledger.append((entry[0], entry[1], entry[2]))
        return ledger

    def load_round_rungs(self) -> dict[str, int]:
        """The target of each round."""
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
        rounds = raw.get("rounds") if isinstance(raw, dict) else None
        if not isinstance(rounds, dict):
            return {}
        bindings: dict[str, int] = {}
        for seal, entry in rounds.items():
            if not isinstance(seal, str) or not isinstance(entry, dict):
                continue
            rung = entry.get("rung_index")
            if not isinstance(rung, bool) and isinstance(rung, int) and rung >= 0:
                bindings[seal] = rung
        return bindings

    def persist(
        self,
        issued_freezes: set[str],
        round_evidence: Mapping[str, object],
        *,
        rung_ledger: list[tuple[str, int, bool]] | None = None,
    ) -> bool:
        """Save the seals and the rounds."""
        rounds: dict[str, dict[str, object]] = {}
        for seal, ev in round_evidence.items():
            try:
                rounds[str(seal)] = {
                    "claim_spec": ev.claim_spec.model_dump(mode="json"),
                    "authorized": [c.model_dump(mode="json") for c in ev.authorized],
                    "collected": {
                        str(h): [s.model_dump(mode="json") for s in stages]
                        for h, stages in ev.collected.items()
                    },
                    # How each candidate was run
                    "exec_provs": {
                        str(h): rec.model_dump(mode="json")
                        for h, rec in (getattr(ev, "exec_provs", {}) or {}).items()
                    },
                    # Target of the round
                    "rung_index": int(getattr(ev, "rung_index", 0)),
                }
            except Exception:  # noqa: BLE001
                continue
        payload: dict[str, object] = {
            "issued_freezes": sorted(str(h) for h in issued_freezes),
            "rounds": rounds,
        }
        if rung_ledger is not None:
            # History of certified rounds
            payload["rung_ledger"] = [
                [str(seal), int(rung), bool(certified)]
                for seal, rung, certified in rung_ledger
            ]
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self._path)
            return True
        except Exception:  # noqa: BLE001
            return False
