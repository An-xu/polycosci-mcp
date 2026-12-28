"""Write the tool calls of a session to a JSON-lines log."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, field_validator

from .tools import ToolCallRecord, ToolCallStatus

__all__ = [
    "MCPSessionEvent",
    "event_from_record",
    "ToolCallSink",
    "JsonlToolCallSink",
    "read_session_events",
    "default_event_log_path",
    "summarize_session",
    "safe_provenance_hash",
    "safe_freeze_seal",
    "safe_tool_name",
]

# sha256 hash
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Tool name
_TOOL_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def safe_provenance_hash(value: object) -> str:
    """Return ``value`` if it is a sha256 hash or empty, else an empty string."""
    return value if isinstance(value, str) and (value == "" or _SHA256_RE.fullmatch(value)) else ""


def safe_freeze_seal(value: object) -> str | None:
    """Return ``value`` if it is a sha256 hash, else ``None``."""
    return value if isinstance(value, str) and _SHA256_RE.fullmatch(value) else None


def safe_tool_name(value: object) -> str:
    """Return ``value`` if it is a valid tool name, else ``"unrecognized_tool"``."""
    return value if isinstance(value, str) and _TOOL_NAME_RE.fullmatch(value) else "unrecognized_tool"

# Environment variable with the path of the log
EVENT_LOG_ENV = "POLYCOSCI_MCP_EVENT_LOG"


def default_event_log_path() -> Path:
    """Path of the session log."""
    env = os.environ.get(EVENT_LOG_ENV)
    if env and env.strip():
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[4] / "tmp" / "mcp_sessions" / "session.jsonl"


class MCPSessionEvent(BaseModel):
    """One logged tool call."""

    model_config = {"frozen": True}

    seq: int
    tool_name: str
    input_sha256: str = ""
    output_sha256: str = ""
    status: str  # "ok" | "failed"
    n_items: int | None = None
    # Seal, if freeze made one
    freeze_hash: str | None = None
    # True if the demo oracle was used
    synthetic: bool = False
    summary: str = ""

    @field_validator("n_items", mode="before")
    @classmethod
    def _n_items_is_nonneg_count(cls, v: object) -> int | None:
        """``n_items`` must be ``None`` or a count."""
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(
                f"n_items must be a non-negative int COUNT (got {v!r}); a float/bool "
                "could carry a per-candidate value into the session event"
            )
        return v

    @field_validator("status")
    @classmethod
    def _status_is_known(cls, v: str) -> str:
        if v not in ("ok", "failed"):
            raise ValueError(f"status must be 'ok' or 'failed', got {v!r}")
        return v

    @field_validator("tool_name")
    @classmethod
    def _tool_name_is_safe(cls, v: str) -> str:
        """Replace an invalid tool name."""
        return safe_tool_name(v)

    @field_validator("input_sha256", "output_sha256")
    @classmethod
    def _provenance_hash_is_safe(cls, v: str) -> str:
        """Drop a value that is not a hash."""
        return safe_provenance_hash(v)

    @field_validator("freeze_hash")
    @classmethod
    def _freeze_hash_is_safe(cls, v: str | None) -> str | None:
        """Drop a value that is not a seal."""
        return None if v is None else safe_freeze_seal(v)


def _summary(
    tool_name: str,
    status: str,
    *,
    n_items: int | None,
    freeze_hash: str | None,
    synthetic: bool,
) -> str:
    """Write one line that sums up a call."""
    if status == "failed":
        return f"{tool_name}: FAILED"
    bits = [f"{tool_name}: ok"]
    if n_items is not None:
        bits.append(f"{n_items} item(s)")
    if freeze_hash:
        bits.append(f"freeze {freeze_hash[:12]}…")
    if synthetic:
        bits.append("synthetic/stub oracle")
    return " · ".join(bits)


def event_from_record(
    seq: int,
    record: ToolCallRecord,
    *,
    tool_name: str | None = None,
    n_items: int | None = None,
    freeze_hash: str | None = None,
    synthetic: bool = False,
) -> MCPSessionEvent:
    """Build the log entry of a tool call."""
    status = "ok" if record.status is ToolCallStatus.OK else "failed"
    tn = safe_tool_name(tool_name if tool_name is not None else record.tool_name)
    fh = safe_freeze_seal(freeze_hash)
    return MCPSessionEvent(
        seq=seq,
        tool_name=tn,
        input_sha256=safe_provenance_hash(record.input_sha256),
        output_sha256=safe_provenance_hash(record.output_sha256),
        status=status,
        n_items=n_items,
        freeze_hash=fh,
        synthetic=synthetic,
        summary=_summary(
            tn,
            status,
            n_items=n_items,
            freeze_hash=fh,
            synthetic=synthetic,
        ),
    )


@runtime_checkable
class ToolCallSink(Protocol):
    """Receives log entries."""

    def emit(self, event: MCPSessionEvent) -> None: ...


class JsonlToolCallSink:
    """Appends each log entry to a file as one JSON line."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def emit(self, event: MCPSessionEvent) -> None:
        line = json.dumps(event.model_dump(), sort_keys=True, separators=(",", ":"))
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def read_session_events(path: str | Path) -> list[MCPSessionEvent]:
    """Read all log entries from a file."""
    p = Path(path)
    if not p.exists():
        return []
    events: list[MCPSessionEvent] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(MCPSessionEvent.model_validate_json(line))
        except ValueError:
            # Skip a broken line
            continue
    return events


def summarize_session(events: list[MCPSessionEvent]) -> dict:
    """Count the calls of a session."""
    tools: dict[str, int] = {}
    freeze_hashes: list[str] = []
    any_synthetic = False
    n_ok = 0
    n_failed = 0
    for event in events:
        tools[event.tool_name] = tools.get(event.tool_name, 0) + 1
        if event.freeze_hash:
            freeze_hashes.append(event.freeze_hash)
        if event.synthetic:
            any_synthetic = True
        if event.status == "ok":
            n_ok += 1
        else:
            n_failed += 1
    return {
        "n_events": len(events),
        "tools": tools,
        "freeze_hashes": freeze_hashes,
        "any_synthetic": any_synthetic,
        "n_ok": n_ok,
        "n_failed": n_failed,
        "last_tool": events[-1].tool_name if events else None,
    }
