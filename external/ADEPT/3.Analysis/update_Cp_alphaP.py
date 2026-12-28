#!/usr/bin/env python3
# Usage: python update_Cp_alphaP.py PID
#
# Updates:
#   ../../RESULTS/CP_MD.csv       (PID, SMILES, CP)
#   ../../RESULTS/ALPHAP_MD.csv   (PID, SMILES, ALPHAP)   [1/K]
#   ../../RESULTS/ALPHAL_MD.csv   (PID, SMILES, ALPHAL)   [1/K] = ALPHAP/3
#
# Reads, if present:
#   <PID>_Cp_result.dat
#   <PID>_alphaP_EMD_result.dat

import os
import sys, csv, re
from pathlib import Path

# --- Config ---
SMILES_CSV = Path("../../..") / "SMILES.csv"
OUT_DIR    = Path("../../RESULTS")
CP_CSV     = OUT_DIR / "CP_MD.csv"
ALPHAP_CSV = OUT_DIR / "ALPHAP_MD.csv"
ALPHAL_CSV = OUT_DIR / "ALPHAL_MD.csv"

PID_COL, SMILES_COL = "PID", "SMILES"
CP_COL, ALPHAP_COL, ALPHAL_COL = "CP", "ALPHAP", "ALPHAL"
# Columns that identify the run
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]
SENTINEL_NAME = ".provenance_migrated.json"

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

def usage():
    print("Usage: python update_properties_csv.py PID")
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

def first_number(text):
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

def read_scalar(path: Path):
    if not path.exists():
        return None
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    s = first_number(txt)
    if s is None:
        return None
    try:
        return float(s)
    except Exception:
        return None

def upsert(csv_path: Path, pid: str, smiles: str, colname: str, value_str: str):
    """Insert or replace this run's row (key: RUN_PID, or PID when RUN_PID is empty)."""
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")
    all_cols = [PID_COL, SMILES_COL, colname] + PROV_COLS

    def row_key(row: dict) -> str:
        rp = (row.get("RUN_PID") or "").strip()
        return rp if rp else (row.get(PID_COL) or "").strip()

    data = {}
    # Stop if the header lacks the expected columns
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            needed = {PID_COL, SMILES_COL, colname}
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
    new_key = run_pid if run_pid else pid
    data[new_key] = {
        PID_COL: canonical_pid or pid,
        SMILES_COL: smiles,
        colname: value_str,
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

def main():
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()

    cp_file     = Path(f"{pid}_Cp_EMD_result.dat")
    alphap_file = Path(f"{pid}_alphaP_EMD_result.dat")

    cp_val     = read_scalar(cp_file)
    alphap_val = read_scalar(alphap_file)
    alphal_val = (alphap_val / 3.0) if alphap_val is not None else None

    smiles = load_smiles(pid)

    any_written = False
    if cp_val is not None:
        upsert(CP_CSV, pid, smiles, CP_COL, f"{cp_val:.8f}")
        print(f"[OK] {cp_file.name}     → {CP_CSV.name}:    {CP_COL}    = {cp_val:.8f}")
        any_written = True
    else:
        print(f"[SKIP] {cp_file.name}: not found or unreadable")

    if alphap_val is not None:
        upsert(ALPHAP_CSV, pid, smiles, ALPHAP_COL, f"{alphap_val:.10e}")
        print(f"[OK] {alphap_file.name} → {ALPHAP_CSV.name}: {ALPHAP_COL}= {alphap_val:.10e}")
        any_written = True
    else:
        print(f"[SKIP] {alphap_file.name}: not found or unreadable")

    if alphal_val is not None:
        upsert(ALPHAL_CSV, pid, smiles, ALPHAL_COL, f"{alphal_val:.10e}")
        print(f"[OK] {alphap_file.name} → {ALPHAL_CSV.name}: {ALPHAL_COL}= {alphal_val:.10e} (ALPHAP/3)")
        any_written = True
    else:
        print(f"[SKIP] ALPHAL: needs {alphap_file.name}; no ALPHAP available")

    if not any_written:
        print("[DONE] Nothing updated.")
    else:
        print("[DONE] Updates complete.")

if __name__ == "__main__":
    main()
