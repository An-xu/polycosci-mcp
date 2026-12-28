"""Saves the record of a run as ``runs/<run_id>/run.json``."""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .agent import RoundFeedback
from .contracts import (
    CandidateRecord,
    ClaimCertificate,
    ClaimSpec,
    SearchProgramCard,
)
from .tools import ToolCallRecord

__all__ = [
    "RUN_FILENAME",
    "RoundRecord",
    "RunRecord",
    "RunStatus",
    "append_event",
    "default_runs_root",
    "latest_run",
    "list_runs",
    "load_run",
    "new_run_id",
    "save_run",
    "utc_now_iso",
]

_log = logging.getLogger(__name__)

# Version of the file format
SCHEMA_VERSION = 1

# File name in each run folder
RUN_FILENAME = "run.json"

# States of a run
RunStatus = Literal[
    "draft",
    "screened",
    "queued",
    "awaiting_approval",
    "certified",
    "max_rounds",
    "budget_exhausted",
    "no_progress",
]


class RoundRecord(BaseModel):
    """One round of the loop."""

    round_index: int
    card: SearchProgramCard | None = None
    frozen_content_hash: str = ""
    frozen_candidate_hashes: list[str] = Field(default_factory=list)
    certificates: list[ClaimCertificate] = Field(default_factory=list)
    certificate_source: str = ""
    status_counts: dict[str, int] = Field(default_factory=dict)
    n_infra_failure: int = 0
    eligibility_report_hash: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    # The step that failed, or None
    failed_stage: str | None = None
    prior_round_feedback: list[RoundFeedback] = Field(default_factory=list)
    n_promoted: int = 0
    proposed_at: str = ""

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_resolve_failed(cls, data: object) -> object:
        """Turn the older field ``resolve_failed`` into ``failed_stage``."""
        if isinstance(data, dict) and "resolve_failed" in data:
            legacy = data.pop("resolve_failed")
            if data.get("failed_stage") is None and legacy:
                data["failed_stage"] = "resolve"
        return data

    @property
    def resolve_failed(self) -> bool:
        """True if the round failed while finding polymers."""
        return self.failed_stage == "resolve"


class RunRecord(BaseModel):
    """One run and all its rounds."""

    schema_version: int = SCHEMA_VERSION
    run_id: str
    created_at: str  # UTC time, ISO-8601
    status: RunStatus = "draft"
    claimspec: ClaimSpec | None = None
    card: SearchProgramCard | None = None
    stage0_resolved: list[CandidateRecord] = Field(default_factory=list)
    stage0_generated: list[CandidateRecord] = Field(default_factory=list)
    gnn_predictions: dict[str, dict[str, float]] = Field(default_factory=dict)
    gnn_score_meta: dict | None = None
    card_history: list[dict] = Field(default_factory=list)
    gnn_input_source: str | None = None
    md_queue: list[dict] = Field(default_factory=list)
    certificates: list[dict] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)

    # Rounds of the loop
    round_records: list[RoundRecord] = Field(default_factory=list)
    current_round: int = 0
    md_budget_total: int = 0
    md_budget_consumed: int = 0
    final_status: str = ""
    # Round in progress, for continuing after a crash
    pending_round: dict | None = None


def utc_now_iso() -> str:
    """The current UTC time."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    """A new run ID: UTC time and a random part."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{stamp}-{uuid.uuid4().hex[:8]}"


def default_runs_root() -> Path:
    """The default ``runs`` folder."""
    return Path(__file__).resolve().parents[4] / "runs"


def _run_path(runs_root: str | Path, run_id: str) -> Path:
    return Path(runs_root) / run_id / RUN_FILENAME


def save_run(runs_root: str | Path, record: RunRecord) -> Path:
    """Save a run."""
    path = _run_path(runs_root, record.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record.model_dump(mode="json"), indent=2)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_run(runs_root: str | Path, run_id: str) -> RunRecord:
    """Load a run."""
    path = _run_path(runs_root, run_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    return RunRecord.model_validate(data)


def list_runs(runs_root: str | Path) -> list[dict]:
    """List all runs, newest first."""
    root = Path(runs_root)
    if not root.exists():
        return []
    entries: list[dict] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        run_file = child / RUN_FILENAME
        if not run_file.exists():
            _log.warning("run dir without %s skipped: %s", RUN_FILENAME, child)
            continue
        try:
            rec = RunRecord.model_validate(
                json.loads(run_file.read_text(encoding="utf-8"))
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("skipping corrupt run file %s: %s", run_file, exc)
            continue
        entries.append(
            {
                "run_id": rec.run_id,
                "created_at": rec.created_at,
                "status": rec.status,
                "n_stage0": len(rec.stage0_resolved) + len(rec.stage0_generated),
                "n_gnn": len(rec.gnn_predictions),
                "n_md_queue": len(rec.md_queue),
                "n_certificates": len(rec.certificates),
                "n_events": len(rec.events),
            }
        )
    entries.sort(key=lambda e: (e["created_at"], e["run_id"]), reverse=True)
    return entries


def latest_run(runs_root: str | Path) -> RunRecord | None:
    """The newest run, or ``None``."""
    for entry in list_runs(runs_root):
        try:
            return load_run(runs_root, entry["run_id"])
        except Exception as exc:  # noqa: BLE001
            _log.warning("latest_run: could not load %s: %s", entry["run_id"], exc)
            continue
    return None


def append_event(record: RunRecord, step: str, message: str) -> RunRecord:
    """Add an event to the run."""
    record.events.append(
        {"ts": utc_now_iso(), "step": str(step), "message": str(message)}
    )
    return record
