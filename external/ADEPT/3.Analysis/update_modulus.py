#!/usr/bin/env python3
# update_modulus.py
# Usage: python update_modulus.py PID
#
# Reads PID-prefixed modulus result files in the *current directory*:
#   {PID}_K_result.dat, {PID}_G1_result.dat, {PID}_G2_result.dat,
#   {PID}_G_result.dat, {PID}_nu_result.dat, {PID}_E_result.dat
#
# Writes/updates six separate CSVs in ../../RESULTS/:
#   K_MD.csv, G1_MD.csv, G2_MD.csv, G_MD.csv, NU_MD.csv, E_MD.csv
#
# Each CSV has columns: PID, SMILES, <property>
# SMILES is looked up from ../../../SMILES.csv (expects headers: PID,SMILES)

import os
import sys, csv, re
from pathlib import Path

# --- Config ---
OUT_DIR        = Path("../../RESULTS")
SMILES_CSV     = Path("../../..") / "SMILES.csv"  # run from POLYMER_DATA/MODULUS/<PID>/
PID_COL        = "PID"
SMILES_COL     = "SMILES"

# Input .dat files (PID-prefixed)
PROP_FILES_BASE = {
    "K(GPa)" : "K_result.dat",
    "G1(GPa)": "G1_result.dat",
    "G2(GPa)": "G2_result.dat",
    "G(GPa)" : "G_result.dat",   # combined shear modulus (Shear Modulus = ...)
    "nu"     : "nu_result.dat",
    "E(GPa)" : "E_result.dat",
}

# Output CSV filenames per property
PROP_OUTFILE = {
    "K(GPa)" : "K_MD.csv",
    "G1(GPa)": "G1_MD.csv",
    "G2(GPa)": "G2_MD.csv",
    "G(GPa)" : "G_MD.csv",       # combined shear modulus
    "nu"     : "NU_MD.csv",
    "E(GPa)" : "E_MD.csv",
}

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
SENTINEL_NAME = ".provenance_migrated.json"
# Columns that identify the run
PROV_COLS = ["RUN_PID", "CANONICAL_PID", "JOB_ID", "JOB_TS_UTC"]

def usage():
    print("Usage: python update_modulus_csv.py PID")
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

def upsert_prop(csv_path: Path, pid: str, smiles: str, prop_col: str, value: str):
    """Insert or replace this run's row (key: RUN_PID, or PID when RUN_PID is empty)."""
    _require_sentinel(csv_path)

    run_pid = os.environ.get("RUN_PID", pid)
    canonical_pid = os.environ.get("CANONICAL_PID", pid)
    job_id = os.environ.get("JOB_ID", "")
    job_ts = os.environ.get("JOB_TS_UTC", "")
    all_cols = [PID_COL, SMILES_COL, prop_col] + PROV_COLS

    def row_key(row: dict) -> str:
        rp = (row.get("RUN_PID") or "").strip()
        return rp if rp else (row.get(PID_COL) or "").strip()

    rows: dict = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            for row in rdr:
                k = row_key(row)
                if not k:
                    continue
                rows[k] = {col: (row.get(col) or "").strip() for col in all_cols}

    new_key = run_pid if run_pid else pid
    prev = rows.get(new_key, {})
    rows[new_key] = {
        PID_COL: canonical_pid or pid,
        # only overwrite SMILES if we have a non-empty lookup, else keep existing
        SMILES_COL: smiles or prev.get(SMILES_COL, ""),
        prop_col: value,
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
        # Write in stable key order
        for key in sorted(rows.keys()):
            w.writerow({col: rows[key].get(col, "") for col in all_cols})
    tmp.replace(csv_path)

def main():
    if len(sys.argv) != 2:
        usage()
    pid = sys.argv[1].strip()
    if not pid:
        usage()

    # Gather values from PID-prefixed files in current directory
    updates = {}
    for prop_col, base in PROP_FILES_BASE.items():
        fname = f"{pid}_{base}"
        p = Path(fname)
        if not p.exists():
            print(f"[SKIP] {fname}: not found")
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            print(f"[SKIP] {fname}: cannot read")
            continue
        val = first_number(txt)
        if val is None:
            print(f"[SKIP] {fname}: no numeric value found")
            continue
        updates[prop_col] = val
        print(f"[OK] {fname}: {prop_col}={val}")

    if not updates:
        print("[INFO] No modulus values found; nothing to write.")
        return

    smiles = load_smiles(pid)

    # Write each property to its own CSV
    for prop_col, val in updates.items():
        out_csv = OUT_DIR / PROP_OUTFILE[prop_col]
        upsert_prop(out_csv, pid, smiles, prop_col, val)
        print(f"[DONE] Updated {out_csv.name} for PID={pid}")

if __name__ == "__main__":
    main()
