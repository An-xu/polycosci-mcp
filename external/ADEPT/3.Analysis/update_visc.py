#!/usr/bin/env python3
# update_visc.py
# Usage: python update_visc.py PID
#
# Reads result files in the *current directory*:
#   {PID}_viscosity_result.dat   -> ../../RESULTS/VISC_MD.csv  (columns: TEMP, VISC)
#   {PID}_diffusion_result.dat   -> ../../RESULTS/D_MD.csv     (columns: TEMP, D)
#
# Looks up SMILES for PID from ../../../SMILES.csv (expects headers: PID,SMILES)

import os
import sys, csv, re
from pathlib import Path
from typing import Optional, Tuple, List

PID_COL, SMILES_COL, TEMP_COL = "PID", "SMILES", "TEMP"
# Columns that identify the run
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
SENTINEL_NAME = ".provenance_migrated.json"

# Locations (relative to POLYMER_DATA/VISCOSITY/<PID>/)
SMILES_CSV = Path("../../..") / "SMILES.csv"
OUT_DIR    = Path("../../RESULTS")

# Source → target mapping
JOBS = [
    # (source_file_pattern, out_csv_name, value_col_name)
    ("{pid}_viscosity_result.dat", "VISC_MD.csv", "VISC"),
    ("{pid}_diffusion_result.dat", "D_MD.csv",    "D"),
]

def usage():
    print("Usage: python update_visc_diff_csv.py PID")
    sys.exit(1)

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

def first_two_numbers(text: str) -> Optional[Tuple[str, str]]:
    nums: List[str] = FLOAT_RE.findall(text)
    if len(nums) < 2:
        return None
    return nums[0], nums[1]  # (TEMP, VALUE)

def load_smiles(pid: str) -> str:
    if not SMILES_CSV.exists():
        return ""
    with SMILES_CSV.open(newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        if not rdr.fieldnames:
            return ""
        lower = {k.lower(): k for k in rdr.fieldnames}
        pid_key = lower.get("pid"); smi_key = lower.get("smiles")
        if not pid_key or not smi_key:
            return ""
        for row in rdr:
            if (row.get(pid_key) or "").strip() == pid:
                return (row.get(smi_key) or "").strip()
    return ""

def upsert(csv_path: Path, pid: str, smiles: str, temp: str, value: str, value_col: str):
    """Insert or replace this run's row (key: RUN_PID, or PID when RUN_PID is empty).

    Columns: PID, SMILES, TEMP, <value_col>, RUN_PID, CANONICAL_PID, JOB_ID, JOB_TS_UTC. If the
    file has another value column, it is renamed to value_col.
    """
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")
    all_cols = [PID_COL, SMILES_COL, TEMP_COL, value_col] + PROV_COLS

    def row_key(row: dict) -> str:
        rp = (row.get("RUN_PID") or "").strip()
        return rp if rp else (row.get(PID_COL) or "").strip()

    existing: dict = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            if rdr.fieldnames:
                # Find the value column of the file
                existing_val_col = value_col
                for c in rdr.fieldnames:
                    if c not in (PID_COL, SMILES_COL, TEMP_COL, *PROV_COLS):
                        existing_val_col = c
                        break
                for row in rdr:
                    norm = {col: (row.get(col) or "") for col in all_cols}
                    norm[PID_COL] = (row.get(PID_COL) or "").strip()
                    norm[value_col] = row.get(existing_val_col, "")
                    k = row_key(row)
                    if k:
                        existing[k] = norm

    new_key = run_pid if run_pid else pid
    existing[new_key] = {
        PID_COL: canonical_pid or pid,
        SMILES_COL: smiles,
        TEMP_COL: temp,
        value_col: value,
        "RUN_PID": run_pid,
        "CANONICAL_PID": canonical_pid or pid,
        "JOB_ID": job_id,
        "JOB_TS_UTC": job_ts,
    }

    # Write to a temporary file, then rename it
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=all_cols, extrasaction="ignore")
        w.writeheader()
        for row in existing.values():
            w.writerow({col: row.get(col, "") for col in all_cols})
    tmp.replace(csv_path)

def main():
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smiles = load_smiles(pid)

    for pattern, out_csv_name, value_col in JOBS:
        src = Path(pattern.format(pid=pid))
        if not src.exists():
            print(f"[SKIP] {src.name}: not found")
            continue

        try:
            text = src.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            print(f"[SKIP] {src.name}: cannot read")
            continue

        pair = first_two_numbers(text)
        if pair is None:
            print(f"[SKIP] {src.name}: expected two numbers (TEMP and {value_col})")
            continue
        temp, val = pair

        out_csv = OUT_DIR / out_csv_name
        upsert(out_csv, pid, smiles, temp, val, value_col)
        print(f"[OK] {src.name} → {out_csv_name}: PID={pid} TEMP={temp} {value_col}={val}")

if __name__ == "__main__":
    main()
