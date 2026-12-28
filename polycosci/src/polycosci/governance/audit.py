"""Show and collect the records of a run.

    python -m polycosci.governance.audit show <run-dir>       print a report
    python -m polycosci.governance.audit collect <run-dir>    copy the records to
audit/runs/<id>/
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

# File names of a run
EVENT_LOG_NAME = "mcp_session.jsonl"
GRANT_NAME = "grant.json"
LEDGER_NAME = "submission_ledger.json"
# Result files of the rounds
CERTIFICATE_GLOBS = ("*certificate*.json", "round_verdict*.json", "verdict*.json")

# Files that may be copied
_COLLECT_NAMES = (
    EVENT_LOG_NAME, GRANT_NAME, LEDGER_NAME, "freeze.json", "claim_spec.json", "candidates.json",
    "grant_request.json",      # request before signing
    "verify_session.jsonl",    # log of the certified rounds
)
_COLLECT_GLOBS = ("*.budget.json",) + CERTIFICATE_GLOBS
_LOG_GLOBS = ("*.log",)
# Files that may hold measured values
_VALUE_BEARING_GLOBS = ("*stage_artifact*.json", "*values*.json", "*.raw.json", "kappa*.csv", "*_artifacts.json")

# Names of measured properties
_PROPERTY_NAMES = frozenset({
    "kappa", "thermal_conductivity", "tg", "density", "rg", "cp", "dc", "ri", "visc",
    "bulk_modulus", "shear_modulus", "young_modulus", "homo", "lumo", "bandgap",
})
# Keys that hold measured values
_VALUE_CONTAINER_KEYS = frozenset({"values", "value_stats"})
# Text such as kappa = 0.4
_TEXT_VALUE_RE = re.compile(
    r"(?i)\b(" + "|".join(sorted(_PROPERTY_NAMES, key=len, reverse=True)) + r")\b\s*[=:]\s*-?\d"
)
# Keys next to a property name that show a measured value
_MEASUREMENT_SIBLINGS = frozenset({
    "value", "mean", "median", "observed", "measured", "result", "results",
    "std", "stdev", "sem", "variance", "raw", "score", "prediction", "predicted",
})

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_KNOWN_STATUS = ("ok", "failed")


@dataclass
class ToolCall:
    """One tool call."""

    seq: int
    tool: str
    status: str
    n_items: int | None
    freeze_hash: str | None
    synthetic: bool


@dataclass
class AuditReport:
    run_dir: str
    grant: dict = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)
    jobs: list[str] = field(default_factory=list)
    certificate: dict | None = None


def _safe_str(v: object, pattern: re.Pattern[str], default: str) -> str:
    return v if isinstance(v, str) and pattern.match(v) else default


def _safe_count(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _read_json(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return raw if isinstance(raw, dict) else {}


def _read_tool_calls(event_log: Path) -> list[ToolCall]:
    """Read the tool calls from the log."""
    if not event_log.exists():
        return []
    calls: list[ToolCall] = []
    for line in event_log.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(rec, dict):
            continue
        seq = _safe_count(rec.get("seq"))
        fh = rec.get("freeze_hash")
        calls.append(
            ToolCall(
                seq=seq if seq is not None else len(calls),
                tool=_safe_str(rec.get("tool_name"), _IDENTIFIER, "unknown_tool"),
                status=rec.get("status") if rec.get("status") in _KNOWN_STATUS else "unknown",
                n_items=_safe_count(rec.get("n_items")),
                freeze_hash=_safe_str(fh, _SHA256, "") or None if fh is not None else None,
                synthetic=rec.get("synthetic") is True,
            )
        )
    return sorted(calls, key=lambda c: c.seq)


def summarize_run_dir(run_dir: str | Path) -> AuditReport:
    """Read the records of a run."""
    d = Path(run_dir)
    grant = _read_json(d / GRANT_NAME)
    ledger = _read_json(d / LEDGER_NAME)
    jobs = sorted(str(v) for v in ledger.values() if isinstance(v, (str, int)))
    certificate = None
    for pattern in CERTIFICATE_GLOBS:
        hits = sorted(d.glob(pattern))
        if hits:
            certificate = _read_json(hits[0])
            break
    return AuditReport(
        run_dir=str(d),
        grant=grant,
        tool_calls=_read_tool_calls(d / EVENT_LOG_NAME),
        jobs=jobs,
        certificate=certificate,
    )


def render(report: AuditReport) -> str:
    """Write the report as text."""
    g = report.grant
    seal = _safe_str(g.get("grant_content_hash"), _SHA256, "")
    lines = [
        f"═══ Governed Run Audit — {report.run_dir} ═══",
        "",
        "Authorization (signed loop grant):",
    ]
    if g:
        lines.append(
            f"  approver={g.get('approver')!r}  approved={g.get('approved')}  "
            f"budget_cap={g.get('budget_cap')}  max_rounds={g.get('max_rounds')}  "
            f"arena={g.get('arena_label')!r}  seal={seal[:12] + '…' if seal else 'n/a'}"
        )
    else:
        lines.append("  (no grant.json in this run dir)")

    lines += ["", "What the agent did (governed tool calls — leak-free, no κ ever):"]
    if report.tool_calls:
        for c in report.tool_calls:
            extra = []
            if c.n_items is not None:
                extra.append(f"{c.n_items} item(s)")
            if c.freeze_hash:
                extra.append(f"seal {c.freeze_hash[:12]}…")
            if c.synthetic:
                extra.append("SYNTHETIC")
            suffix = (" · " + " · ".join(extra)) if extra else ""
            lines.append(f"  [{c.seq}] {c.tool:<22} {c.status:<7}{suffix}")
    else:
        lines.append("  (no MCP event log in this run dir)")

    lines += ["", "What ran on the cluster (real MD submissions):"]
    lines += [f"  job {j}" for j in report.jobs] or ["  (no submissions recorded)"]

    lines += ["", "Result:"]
    fields = _safe_cert_fields(report.certificate) if report.certificate else []
    if fields:
        lines.append("  " + "  ".join(f"{k}={v}" for k, v in fields))
    elif report.certificate:
        lines.append("  (certificate present, but all fields were withheld as malformed/unsafe)")
    else:
        lines.append("  (no certificate yet — the round has not been certified / MD still running)")
    return "\n".join(lines)


def audit_run(run_dir: str | Path) -> str:
    """Report of a run folder."""
    return render(summarize_run_dir(run_dir))


def render_markdown(report: AuditReport, *, title: str | None = None) -> str:
    """Write the report as Markdown."""
    g = report.grant
    seal = _safe_str(g.get("grant_content_hash"), _SHA256, "")
    lines = [
        f"# Governed Run Audit — `{title or Path(report.run_dir).name}`",
        "",
        "_What the agent did · what ran on the cluster · the result. Leak-free by construction —",
        "no per-candidate κ/Tg/density ever appears here (those live only in the oracle, never on this path)._",
        "",
        "## Authorization (signed loop grant)",
        "",
    ]
    if g:
        lines += [
            "| field | value |",
            "|---|---|",
            f"| approver | `{g.get('approver')}` |",
            f"| approved | `{g.get('approved')}` |",
            f"| budget_cap | `{g.get('budget_cap')}` |",
            f"| max_rounds | `{g.get('max_rounds')}` |",
            f"| arena | `{g.get('arena_label')}` |",
            f"| grant seal | `{(seal[:16] + '…') if seal else 'n/a'}` |",
        ]
    else:
        lines.append("_(no grant.json in this run)_")

    lines += ["", "## What the agent did (governed tool calls — leak-free, no κ)", ""]
    if report.tool_calls:
        lines += ["| # | tool | status | items | seal | mode |", "|---|---|---|---|---|---|"]
        for c in report.tool_calls:
            lines.append(
                f"| {c.seq} | `{c.tool}` | {c.status} | "
                f"{c.n_items if c.n_items is not None else ''} | "
                f"{(c.freeze_hash[:12] + '…') if c.freeze_hash else ''} | "
                f"{'SYNTHETIC' if c.synthetic else 'real'} |"
            )
    else:
        lines.append("_(no MCP event log in this run)_")

    lines += ["", "## What ran on the cluster (real MD submissions)", ""]
    lines += [f"- job `{j}`" for j in report.jobs] or ["_(no submissions recorded)_"]

    lines += ["", "## Result", ""]
    fields = _safe_cert_fields(report.certificate) if report.certificate else []
    if fields:
        lines += ["| field | value |", "|---|---|"]
        lines += [f"| {k} | `{v}` |" for k, v in fields]
    elif report.certificate:
        lines.append("_(certificate present, but all fields were withheld as malformed/unsafe)_")
    else:
        lines.append("_(no certificate yet — round not certified / MD still running)_")
    return "\n".join(lines) + "\n"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _derive_run_id(report: AuditReport, src: Path) -> str:
    """Name of the run: the grant, the first seal, or the folder."""
    seal = _safe_str(report.grant.get("grant_content_hash"), _SHA256, "")
    if seal:
        return f"grant-{seal[:12]}"
    for c in report.tool_calls:
        if c.freeze_hash:
            return f"freeze-{c.freeze_hash[:12]}"
    return f"run-{re.sub(r'[^A-Za-z0-9_.-]', '_', src.name) or 'unnamed'}"


def _collectable(src: Path, include_logs: bool) -> list[Path]:
    """The files that may be copied."""
    globs = (*_COLLECT_GLOBS, *(_LOG_GLOBS if include_logs else ()))
    candidates = [src / n for n in _COLLECT_NAMES]
    for pat in globs:
        candidates.extend(sorted(src.glob(pat)))
    seen: dict[str, Path] = {}
    for p in candidates:
        if p.is_file() and not any(p.match(g) for g in _VALUE_BEARING_GLOBS):
            seen[p.name] = p
    return [seen[k] for k in sorted(seen)]


def _excluded_value_bearing(src: Path) -> list[str]:
    """The files that are left out because they may hold measured values."""
    out: set[str] = set()
    for pat in _VALUE_BEARING_GLOBS:
        out.update(p.name for p in src.glob(pat) if p.is_file())
    return sorted(out)


def _looks_numeric(s: str) -> bool:
    """True if the text is a number."""
    try:
        float(s.strip())
        return True
    except (ValueError, AttributeError):
        return False


def _json_has_value(obj: object) -> bool:
    """True if the JSON value holds a measured value."""
    if isinstance(obj, dict):
        # A property name next to a number
        if any(isinstance(v, str) and v.lower() in _PROPERTY_NAMES for v in obj.values()) and any(
            str(k).lower() in _MEASUREMENT_SIBLINGS for k in obj
        ):
            return True
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _VALUE_CONTAINER_KEYS:
                return True
            if kl in _PROPERTY_NAMES and (
                (isinstance(v, (int, float)) and not isinstance(v, bool))
                or (isinstance(v, str) and _looks_numeric(v))
            ):
                return True
            if _json_has_value(v):
                return True
        return False
    if isinstance(obj, list):
        return any(_json_has_value(x) for x in obj)
    if isinstance(obj, str):
        return bool(_TEXT_VALUE_RE.search(obj))
    return False


def _file_is_value_free(path: Path) -> bool:
    """True if the file holds no measured value."""
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return False  # cannot be read
    name = path.name.lower()
    if name.endswith(".jsonl"):
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                return False  # broken line
            if _json_has_value(obj):
                return False
        return True
    if name.endswith(".json"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return False
        return not _json_has_value(obj)
    return not _TEXT_VALUE_RE.search(text)  # other text


def _safe_cert_fields(cert: dict) -> list[tuple[str, str]]:
    """Keep only valid fields of a certificate."""
    out: list[tuple[str, str]] = []
    if isinstance(cert.get("certified"), bool):
        out.append(("certified", str(cert["certified"])))
    for k in ("n_candidates", "n_infra_failure"):
        v = cert.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            out.append((k, str(v)))
    sc = cert.get("status_counts")
    if isinstance(sc, dict) and sc and all(
        isinstance(kk, str) and kk.lower() not in _PROPERTY_NAMES
        and isinstance(vv, int) and not isinstance(vv, bool) and vv >= 0
        for kk, vv in sc.items()
    ):
        out.append(("status_counts", ", ".join(f"{kk}={vv}" for kk, vv in sorted(sc.items()))))
    sh = _safe_str(cert.get("seal_hash"), _SHA256, "")
    if sh:
        out.append(("seal_hash", sh[:16] + "…"))
    return out


def collect_run(
    source_dir: str | Path,
    *,
    audit_root: str | Path = "audit/runs",
    run_id: str | None = None,
    include_logs: bool = False,
) -> Path:
    """Copy the records of a run into one folder."""
    src = Path(source_dir)
    if not src.is_dir():
        raise NotADirectoryError(f"not a run directory: {src}")
    report = summarize_run_dir(src)
    rid = run_id or _derive_run_id(report, src)
    root = Path(audit_root)
    dest = root / rid
    # Start with an empty folder
    if dest.exists():
        if dest.resolve() == root.resolve() or dest.name != rid:
            raise ValueError(f"refusing to clear an unexpected audit destination: {dest}")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    collected: list[dict] = []
    withheld: set[str] = set(_excluded_value_bearing(src))
    for p in _collectable(src, include_logs):
        if _file_is_value_free(p):
            target = dest / p.name
            shutil.copy2(p, target)
            collected.append({"name": p.name, "sha256": _sha256_file(target), "bytes": target.stat().st_size})
        else:
            withheld.add(p.name)  # holds a measured value

    summary_path = dest / "SUMMARY.md"
    summary_path.write_text(render_markdown(report, title=rid), encoding="utf-8")
    collected.append(  # List every file of the folder
        {"name": "SUMMARY.md", "sha256": _sha256_file(summary_path), "bytes": summary_path.stat().st_size}
    )
    manifest = {
        "run_id": rid,
        "source_dir": str(src),
        "include_logs": bool(include_logs),
        "collected": collected,
        "excluded_value_bearing": sorted(withheld),
        "note": (
            "Leak-free audit bundle: every file is CONTENT-verified value-free before copying (not "
            "merely allow-listed by name); per-candidate oracle values (κ/Tg/density) are never "
            "collected. Raw agent logs are excluded by default. SUMMARY.md is the human-readable view; "
            "each entry carries a sha256 for tamper-evidence."
        ),
    }
    (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return dest


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in {"show", "collect", "-h", "--help"}:
        raw = ["show", *raw]  # ``audit <run-dir>`` means ``audit show <run-dir>``

    parser = argparse.ArgumentParser(
        prog="polycosci.governance.audit",
        description="Human-readable audit of a governed run (what the agent did / ran / result).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_show = sub.add_parser("show", help="render a run dir's audit report to stdout")
    p_show.add_argument("run_dir", help="a run dir (mcp_session.jsonl / grant.json / submission_ledger.json)")
    p_collect = sub.add_parser("collect", help="consolidate a run's leak-free files into audit/runs/<id>/")
    p_collect.add_argument("source_dir", help="the run directory to consolidate")
    p_collect.add_argument("--audit-root", default="audit/runs", help="where the per-run folder is created (default: audit/runs)")
    p_collect.add_argument("--run-id", default=None, help="override the derived run id")
    p_collect.add_argument(
        "--with-logs",
        action="store_true",
        help="ALSO copy raw agent *.log transcripts (off by default — logs carry local paths; still content-scanned)",
    )
    ns = parser.parse_args(raw)

    if ns.cmd == "collect":
        dest = collect_run(ns.source_dir, audit_root=ns.audit_root, run_id=ns.run_id, include_logs=ns.with_logs)
        print(f"consolidated -> {dest}\n")
        print(audit_run(dest))
        return 0
    print(audit_run(ns.run_dir))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
