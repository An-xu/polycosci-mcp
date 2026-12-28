"""Save a copy of the inputs and the log of every server session.

Set ``POLYCOSCI_MCP_AUDIT=off`` to turn it off.
"""
from __future__ import annotations

import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from .audit import EVENT_LOG_NAME, audit_run, collect_run
from .mcp_session_log import (
    EVENT_LOG_ENV,
    JsonlToolCallSink,
    MCPSessionEvent,
    ToolCallSink,
)

# Environment variables
AUDIT_ENABLED_ENV = "POLYCOSCI_MCP_AUDIT"          # "off" -> disabled
AUDIT_ROOT_ENV = "POLYCOSCI_MCP_AUDIT_ROOT"        # folder for the copies

# Environment variables of the run inputs and the names of their copies
_INPUT_COPY_MAP: dict[str, str] = {
    "POLYCOSCI_LOOP_GRANT": "grant.json",
    "POLYCOSCI_CLAIM_SPEC": "claim_spec.json",
    "POLYCOSCI_CLAIM_LADDER": "claim_ladder.json",
    "POLYCOSCI_SUBMISSION_LEDGER": "submission_ledger.json",
}
_BUDGET_ENV = "POLYCOSCI_GRANT_BUDGET"
_BUDGET_NAME = "grant.budget.json"


def default_audit_root() -> Path:
    """Default folder: ``<repo>/tmp/mcp_audit``."""
    return Path(__file__).resolve().parents[4] / "tmp" / "mcp_audit"


def _audit_disabled(env: Mapping[str, str]) -> bool:
    return str(env.get(AUDIT_ENABLED_ENV, "")).strip().lower() == "off"


def _generate_run_id(now: datetime | None = None) -> str:
    """A run ID made of the UTC time and a short random part."""
    stamp = (now or datetime.now()).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _stderr(message: str) -> None:
    print(f"[polycosci-mcp-audit] {message}", file=sys.stderr, flush=True)


class FanoutToolCallSink:
    """Sends every log entry to several sinks."""

    def __init__(self, sinks: Iterable[ToolCallSink]) -> None:
        self._sinks: list[ToolCallSink] = list(sinks)

    def emit(self, event: MCPSessionEvent) -> None:
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:  # noqa: BLE001
                pass


class MCPAuditSession:
    """The saved copy of one server session."""

    def __init__(self, *, run_id: str, snapshot_dir: Path) -> None:
        self.run_id = run_id
        self.snapshot_dir = snapshot_dir
        self.run_dir = snapshot_dir / "run"
        self.bundle_dir = snapshot_dir / "bundle"
        self.private_dir = snapshot_dir / "private"

    @classmethod
    def create(
        cls,
        env: Mapping[str, str],
        *,
        run_id: str | None = None,
        now: datetime | None = None,
    ) -> "MCPAuditSession | None":
        """Create the folders of the copy, or return None when it is turned off."""
        if _audit_disabled(env):
            return None
        explicit_root = env.get(AUDIT_ROOT_ENV)
        event_log = env.get(EVENT_LOG_ENV)
        if explicit_root:
            audit_root = Path(explicit_root)
        elif event_log:
            # With a per-run event log, save next to it
            audit_root = Path(event_log).resolve().parent / "snapshots"
        else:
            audit_root = default_audit_root()
        rid = run_id or _generate_run_id(now)
        snapshot = audit_root / rid
        session = cls(run_id=rid, snapshot_dir=snapshot)
        try:
            for directory in (session.run_dir, session.bundle_dir, session.private_dir):
                directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _stderr(f"snapshot disabled (cannot create {snapshot}): {type(exc).__name__}")
            return None
        return session

    @property
    def event_log_path(self) -> Path:
        """Path of this session's log."""
        return self.run_dir / EVENT_LOG_NAME

    def build_sink(self, latest_log_path: Path | str) -> FanoutToolCallSink:
        """A sink that writes to the latest log and to this session's log."""
        return FanoutToolCallSink(
            [JsonlToolCallSink(latest_log_path), JsonlToolCallSink(self.event_log_path)]
        )

    def copy_inputs(self, env: Mapping[str, str]) -> None:
        """Copy the input files of the run."""
        for var, name in _INPUT_COPY_MAP.items():
            self._copy_if_file(env.get(var), self.run_dir / name)
        budget = env.get(_BUDGET_ENV)
        if not budget:
            grant = env.get("POLYCOSCI_LOOP_GRANT")
            budget = f"{grant}.budget.json" if grant else None
        self._copy_if_file(budget, self.run_dir / _BUDGET_NAME)

    def mark_startup_failed(self, exc: BaseException) -> None:
        """Write a note when the server could not start."""
        try:
            (self.snapshot_dir / "STARTUP_FAILED.txt").write_text(
                f"run_id: {self.run_id}\n"
                f"startup failed before serving: {type(exc).__name__}\n"
                "(raw error text withheld; see the launcher's stderr for detail)\n",
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            _stderr(f"could not write STARTUP_FAILED.txt for {self.run_id}")

    def finalize(self) -> None:
        """Write the summary and a copy of the files that hold no measured values."""
        try:
            summary = audit_run(self.run_dir)
            (self.snapshot_dir / "SUMMARY.txt").write_text(summary, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            _stderr(f"SUMMARY.txt for {self.run_id} failed: {type(exc).__name__}")
        try:
            collect_run(self.run_dir, audit_root=self.bundle_dir, run_id=self.run_id)
        except Exception as exc:  # noqa: BLE001
            _stderr(f"bundle for {self.run_id} failed: {type(exc).__name__}")

    @staticmethod
    def _copy_if_file(src: str | None, dest: Path) -> None:
        if src and Path(src).is_file():
            try:
                shutil.copy2(src, dest)
            except Exception:  # noqa: BLE001
                _stderr(f"could not copy run input -> {dest.name}")
