#!/usr/bin/env python3
"""Write the thermal conductivity of a run to POLYMER_DATA/RESULTS/TC_MD.csv.

Columns: PID, SMILES, TC, STD, RUN_PID, CANONICAL_PID, JOB_ID, JOB_TS_UTC. The last four come
from the environment (set by ADEPT/Files/files.sh).

Usage: python3 update_TC.py PID
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

PID_COL, SMILES_COL, VALUE_COL = "PID", "SMILES", "TC"
# Column with the standard deviation
STD_COL = "STD"
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]
ALL_COLS = [PID_COL, SMILES_COL, VALUE_COL, STD_COL] + PROV_COLS
SENTINEL_NAME = ".provenance_migrated.json"
SMILES_CSV = Path("../../..") / "SMILES.csv"
OUT_DIR = Path("../../RESULTS")
OUT_CSV = OUT_DIR / "TC_MD.csv"
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def usage() -> None:
    print("Usage: python3 update_TC.py PID", file=sys.stderr)
    sys.exit(1)


def first_number(text: str) -> str | None:
    m = FLOAT_RE.search(text)
    return m.group(0) if m else None


def result_numbers(text: str) -> tuple[str | None, str]:
    """Read ``(mean, std)`` from a calc_TC result file; mean is None and std is "" when the number
    is missing.
    """
    nums = FLOAT_RE.findall(text)
    if not nums:
        return None, ""
    return nums[0], (nums[1] if len(nums) > 1 else "")


def load_smiles(pid: str) -> str:
    if not SMILES_CSV.exists():
        return ""
    with SMILES_CSV.open(newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        if not rdr.fieldnames:
            return ""
        lower = {k.lower(): k for k in rdr.fieldnames}
        pid_key = lower.get("pid")
        smi_key = lower.get("smiles")
        if not pid_key or not smi_key:
            return ""
        for row in rdr:
            if (row.get(pid_key) or "").strip() == pid:
                return (row.get(smi_key) or "").strip()
    return ""


def _require_sentinel(csv_path: Path) -> None:
    """Stop if the results folder was not set up with migrate_results_headers.py."""
    sentinel = csv_path.parent / SENTINEL_NAME
    if not sentinel.exists():
        sys.exit(
            f"[FATAL] {csv_path.name}: provenance migration sentinel "
            f"{sentinel} is missing. Run "
            "`python3 scripts/migrate_results_headers.py POLYMER_DATA/RESULTS` "
            "before attempting shared-CSV writes."
        )


def upsert(csv_path: Path, pid: str, smiles: str, value: str, std: str = "") -> None:
    """Insert or replace one row (key: RUN_PID, or PID when RUN_PID is empty)."""
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")

    # Key of a row: RUN_PID, or PID when RUN_PID is empty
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
                    f"[FATAL] {csv_path.name}: header malformed — expected "
                    f"at least {PID_COL} column. Re-run migration."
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
        STD_COL: std,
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
            # Fill missing columns with blanks
            full = {col: row.get(col, "") for col in ALL_COLS}
            w.writerow(full)
    tmp.replace(csv_path)


def main() -> int:
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()

    src = Path(f"{pid}_TC_result.dat")
    if not src.exists():
        print(f"[SKIP] {src.name}: not found")
        return 0

    try:
        text = src.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        print(f"[SKIP] {src.name}: cannot read")
        return 0

    val, std = result_numbers(text)
    if val is None:
        print(f"[SKIP] {src.name}: no numeric value found")
        return 0
    if not std:
        # Without a second number, STD stays blank
        print(f"[WARN] {src.name}: no second (std) number — STD left blank")

    smiles = load_smiles(pid)
    upsert(OUT_CSV, pid, smiles, val, std)
    print(
        f"[OK] {src.name} → {OUT_CSV.name}: PID={pid} "
        f"RUN_PID={os.environ.get('RUN_PID','')} {VALUE_COL}={val} {STD_COL}={std or '-'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
