#!/usr/bin/env python3
# Usage: python update_DC.py PID
# Example: python update_DC.py P010003

import os
import sys, csv, re
from pathlib import Path

# --- Column names (fixed) ---
PID_COL, SMILES_COL = "PID", "SMILES"
# Columns that identify the run
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]

# --- Locations (relative to POLYMER_DATA/DIELECTRIC_CONSTANT/<PID>/) ---
SMILES_CSV = Path("../../..") / "SMILES.csv"   # up to the project root
OUT_DIR    = Path("../../RESULTS")             # results directory

# --- Regex to grab the first float in a text file ---
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# --- Properties to process (filename tail, output CSV, value column) ---
PROPS = [
    ("refractive_index_polymer_result.dat",               "RI_MD.csv",  "RI"),
    ("dielectric_constant_dipole_result.dat",             "DCD_MD.csv", "DCD"),
    ("dielectric_constant_electronic_polymer_result.dat", "DCE_MD.csv", "DCE"),
    ("dielectric_constant_total_result.dat",              "DC_MD.csv",  "DC"),
    ("permittivity_total_result.dat",                     "PE_MD.csv",  "PE"),
]

SENTINEL_NAME = ".provenance_migrated.json"

def usage():
    print("Usage: python update_props_csv.py PID")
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

def first_number(text: str):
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
        pid_k, smi_k = lower.get("pid"), lower.get("smiles")
        if not pid_k or not smi_k:
            return ""
        for row in rdr:
            if (row.get(pid_k) or "").strip() == pid:
                return (row.get(smi_k) or "").strip()
    return ""

def upsert(csv_path: Path, pid: str, smiles: str, value_col: str, value: str):
    """Insert or replace this run's row (key: RUN_PID, or PID when RUN_PID is empty)."""
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")
    all_cols = [PID_COL, SMILES_COL, value_col] + PROV_COLS

    def row_key(row: dict) -> str:
        rp = (row.get("RUN_PID") or "").strip()
        return rp if rp else (row.get(PID_COL) or "").strip()

    data = {}
    # Read the rows; stop if the header lacks the expected columns
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            needed = {PID_COL, SMILES_COL, value_col}
            if rdr.fieldnames is None or not needed.issubset(rdr.fieldnames):
                sys.exit(
                    f"[FATAL] {csv_path.name}: header malformed (expected at least "
                    f"{sorted(needed)}) — re-run migration; refusing a rewrite that "
                    "would silently drop existing rows."
                )
            for row in rdr:
                k = row_key(row)
                if k:
                    data[k] = {col: (row.get(col) or "") for col in all_cols}
    # upsert this run's row
    new_key = run_pid if run_pid else pid
    data[new_key] = {
        PID_COL: canonical_pid or pid,
        SMILES_COL: smiles,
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
        for v in data.values():
            w.writerow({col: v.get(col, "") for col in all_cols})
    tmp.replace(csv_path)

def process_prop(pid: str, smiles: str, src_tail: str, out_csv_name: str, value_col: str):
    src = Path(f"{pid}_{src_tail}")
    if not src.exists():
        print(f"[SKIP] {src.name}: not found"); return
    try:
        val = first_number(src.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        print(f"[SKIP] {src.name}: cannot read"); return
    if val is None:
        print(f"[SKIP] {src.name}: no numeric value found"); return
    out_csv = OUT_DIR / out_csv_name
    upsert(out_csv, pid, smiles, value_col, val)
    print(f"[OK] {src.name} → {out_csv.name}: PID={pid} {value_col}={val}")

def main():
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()

    smiles = load_smiles(pid)
    for src_tail, out_csv_name, value_col in PROPS:
        process_prop(pid, smiles, src_tail, out_csv_name, value_col)

if __name__ == "__main__":
    main()
