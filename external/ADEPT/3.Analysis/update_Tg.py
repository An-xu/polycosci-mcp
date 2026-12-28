#!/usr/bin/env python3
"""Write the Tg of a run to POLYMER_DATA/RESULTS/TG_MD.csv.

Columns: PID, SMILES, TG, RUN_PID, CANONICAL_PID, JOB_ID, JOB_TS_UTC. The last four come from
the environment (set by ADEPT/Files/files.sh).

Usage: python3 update_Tg.py PID
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

PID_COL, SMILES_COL, VALUE_COL = "PID", "SMILES", "TG"
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]
ALL_COLS = [PID_COL, SMILES_COL, VALUE_COL] + PROV_COLS
SENTINEL_NAME = ".provenance_migrated.json"

SMILES_CSV = Path("../../..") / "SMILES.csv"
OUT_DIR = Path("../../RESULTS")
OUT_CSV = OUT_DIR / "TG_MD.csv"
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def usage() -> None:
    print("Usage: python3 update_Tg.py PID", file=sys.stderr)
    sys.exit(1)


def first_number(text: str) -> str | None:
    m = FLOAT_RE.search(text)
    return m.group(0) if m else None


def load_smiles(pid: str) -> str:
    if not SMILES_CSV.exists():
        return ""
    with SMILES_CSV.open(newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        if not rdr.fieldnames:
            return ""
        lower = {k.lower(): k for k in rdr.fieldnames}
        pid_k = lower.get("pid")
        smi_k = lower.get("smiles")
        if not pid_k or not smi_k:
            return ""
        for row in rdr:
            if (row.get(pid_k) or "").strip() == pid:
                return (row.get(smi_k) or "").strip()
    return ""


def _require_sentinel(csv_path: Path) -> None:
    sentinel = csv_path.parent / SENTINEL_NAME
    if not sentinel.exists():
        sys.exit(
            f"[FATAL] {csv_path.name}: provenance migration sentinel "
            f"{sentinel} is missing. Run "
            "`python3 scripts/migrate_results_headers.py POLYMER_DATA/RESULTS` "
            "before attempting shared-CSV writes."
        )


def upsert(csv_path: Path, pid: str, smiles: str, value: str) -> None:
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")

    def row_key(row: dict[str, str]) -> str:
        rp = (row.get("RUN_PID") or "").strip()
        if rp:
            return rp
        return (row.get(PID_COL) or "").strip()

    existing: dict[str, dict[str, str]] = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            if rdr.fieldnames is None or PID_COL not in rdr.fieldnames:
                sys.exit(
                    f"[FATAL] {csv_path.name}: header malformed — "
                    "re-run migration."
                )
            for row in rdr:
                k = row_key(row)
                if k:
                    existing[k] = row

    new_key = run_pid if run_pid else pid
    existing[new_key] = {
        PID_COL: canonical_pid or pid,
        SMILES_COL: smiles,
        VALUE_COL: value,
        "RUN_PID": run_pid,
        "CANONICAL_PID": canonical_pid or pid,
        "JOB_ID": job_id,
        "JOB_TS_UTC": job_ts,
    }

    # Write to a temporary file, then rename it
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLS, extrasaction="ignore")
        w.writeheader()
        for row in existing.values():
            full = {col: row.get(col, "") for col in ALL_COLS}
            w.writerow(full)
    tmp.replace(csv_path)


def main() -> int:
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()
    src = Path(f"{pid}_Tg_result.dat")
    if not src.exists():
        print(f"[SKIP] {src.name}: not found")
        return 0
    try:
        text = src.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        print(f"[SKIP] {src.name}: cannot read")
        return 0
    val = first_number(text)
    if val is None:
        print(f"[SKIP] {src.name}: no numeric value found")
        return 0
    smiles = load_smiles(pid)
    upsert(OUT_CSV, pid, smiles, val)
    print(
        f"[OK] {src.name} → {OUT_CSV.name}: PID={pid} "
        f"RUN_PID={os.environ.get('RUN_PID','')} {VALUE_COL}={val}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
