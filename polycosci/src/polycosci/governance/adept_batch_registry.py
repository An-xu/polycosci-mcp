"""Saves raw measurement batches, so that they are still there after a restart."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from .adept_primitives import AdeptMeasurementBatch
from .submission_ledger import is_valid_job_id

__all__ = ["AdeptBatchRegistry"]


class AdeptBatchRegistry:
    """JSON file with the batches."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> dict[str, AdeptMeasurementBatch]:
        """Load the batches; a missing or broken file counts as empty."""
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
        if not isinstance(raw, dict):
            return {}
        raw_batches = raw.get("batches", {})
        if not isinstance(raw_batches, dict):
            return {}
        batches: dict[str, AdeptMeasurementBatch] = {}
        for batch_id, entry in raw_batches.items():
            if not isinstance(batch_id, str) or not isinstance(entry, dict):
                continue
            try:
                batch = AdeptMeasurementBatch.model_validate(entry)
            except Exception:  # noqa: BLE001
                continue
            if batch.batch_id != batch_id:
                continue
            if any(not is_valid_job_id(job.job_id) for job in batch.jobs):
                continue
            batches[batch_id] = batch
        return batches

    def persist(self, batches: Mapping[str, AdeptMeasurementBatch]) -> bool:
        """Save all batches."""
        dumped: dict[str, object] = {}
        for batch_id, batch in batches.items():
            try:
                dumped[str(batch_id)] = batch.model_dump(mode="json")
            except Exception:  # noqa: BLE001
                continue
        payload = {"batches": dumped}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self._path)
            return True
        except Exception:  # noqa: BLE001
            return False
