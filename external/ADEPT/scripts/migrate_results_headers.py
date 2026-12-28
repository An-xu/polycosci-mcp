#!/usr/bin/env python3
"""Set up the shared result files in POLYMER_DATA/RESULTS.

This script adds the run columns to every result file, creates missing files, and writes the
marker file .provenance_migrated.json, which the update scripts check. Running it again changes
nothing.

Columns: PID, SMILES, <VALUE>[, STD], RUN_PID, CANONICAL_PID, JOB_ID, JOB_TS_UTC

Usage: python3 migrate_results_headers.py <results_dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROVENANCE_COLUMNS = [
    "RUN_PID",
    "CANONICAL_PID",
    "JOB_ID",
    "JOB_TS_UTC",
]

TARGET_FILES = [
    "TC_MD.csv",
    "RHO_MD.csv",
    "RG_MD.csv",
    "TG_MD.csv",
    "ALPHA_DFT.csv",
    "ERIMONO_DFT.csv",
    "EDCMONO_DFT.csv",
    "ETOTAL_DFT.csv",
    "HOMO_DFT.csv",
    "LUMO_DFT.csv",
    "MU_DFT.csv",
    "EPERMONO_DFT.csv",
    "BANDGAP_DFT.csv",
    "VISC_MD.csv",
    "D_MD.csv",
    "CP_MD.csv",
    "ALPHAP_MD.csv",
    "ALPHAL_MD.csv",
    "K_MD.csv",
    "G1_MD.csv",
    "G2_MD.csv",
    "G_MD.csv",
    "NU_MD.csv",
    "E_MD.csv",
    "RI_MD.csv",
    "DCD_MD.csv",
    "DCE_MD.csv",
    "DC_MD.csv",
    "PE_MD.csv",
]

# Columns of each file without the run columns
BASE_COLUMNS = {
    "TC_MD.csv": ["PID", "SMILES", "TC"],
    "RHO_MD.csv": ["PID", "SMILES", "RHO"],
    "RG_MD.csv": ["PID", "SMILES", "RG"],
    "TG_MD.csv": ["PID", "SMILES", "TG"],
    "ALPHA_DFT.csv": ["PID", "SMILES", "ALPHA"],
    "ERIMONO_DFT.csv": ["PID", "SMILES", "ERIMONO"],
    "EDCMONO_DFT.csv": ["PID", "SMILES", "EDCMONO"],
    "ETOTAL_DFT.csv": ["PID", "SMILES", "ETOTAL"],
    "HOMO_DFT.csv": ["PID", "SMILES", "HOMO"],
    "LUMO_DFT.csv": ["PID", "SMILES", "LUMO"],
    "MU_DFT.csv": ["PID", "SMILES", "MU"],
    "EPERMONO_DFT.csv": ["PID", "SMILES", "EPERMONO"],
    "BANDGAP_DFT.csv": ["PID", "SMILES", "BANDGAP"],
    # Value columns match adept_wrapper._VALUE_COLUMN_BY_FILE
    "VISC_MD.csv": ["PID", "SMILES", "TEMP", "VISC"],
    "D_MD.csv": ["PID", "SMILES", "TEMP", "D"],
    "CP_MD.csv": ["PID", "SMILES", "CP"],
    "ALPHAP_MD.csv": ["PID", "SMILES", "ALPHAP"],
    "ALPHAL_MD.csv": ["PID", "SMILES", "ALPHAL"],
    "K_MD.csv": ["PID", "SMILES", "K(GPa)"],
    "G1_MD.csv": ["PID", "SMILES", "G1(GPa)"],
    "G2_MD.csv": ["PID", "SMILES", "G2(GPa)"],
    "G_MD.csv": ["PID", "SMILES", "G(GPa)"],
    "NU_MD.csv": ["PID", "SMILES", "nu"],
    "E_MD.csv": ["PID", "SMILES", "E(GPa)"],
    "RI_MD.csv": ["PID", "SMILES", "RI"],
    "DCD_MD.csv": ["PID", "SMILES", "DCD"],
    "DCE_MD.csv": ["PID", "SMILES", "DCE"],
    "DC_MD.csv": ["PID", "SMILES", "DC"],
    "PE_MD.csv": ["PID", "SMILES", "PE"],
}

SENTINEL = ".provenance_migrated.json"
SCHEMA_VERSION = "v2"


def _has_provenance(header: list[str]) -> bool:
    return all(col in header for col in PROVENANCE_COLUMNS)


def _create_with_canonical_header(csv_path: Path) -> None:
    """Create a missing file with the full header."""
    header = BASE_COLUMNS[csv_path.name] + PROVENANCE_COLUMNS
    tmp = csv_path.with_suffix(csv_path.suffix + ".migrate.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerow(header)
    tmp.replace(csv_path)


def _migrate_single(csv_path: Path) -> tuple[int, int, bool]:
    """Add the run columns to one file and return (rows_before, rows_after, was_already_migrated).
    """
    if not csv_path.exists():
        return (0, 0, False)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)

    if not rows:
        return (0, 0, False)

    header, body = rows[0], rows[1:]
    if _has_provenance(header):
        return (len(body), len(body), True)

    # New header with the run columns
    new_header = header + PROVENANCE_COLUMNS

    # Backup timestamped copy before rewriting.
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = csv_path.with_suffix(csv_path.suffix + f".bak.{ts}")
    shutil.copy2(csv_path, backup)

    # Extend every row with blank provenance.
    new_body = [row + [""] * len(PROVENANCE_COLUMNS) for row in body]

    # Write atomically via *.tmp + rename.
    tmp = csv_path.with_suffix(csv_path.suffix + ".migrate.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(new_header)
        writer.writerows(new_body)

    # Validate row count on disk before committing.
    with tmp.open("r", encoding="utf-8", newline="") as fh:
        validator = csv.reader(fh)
        validated = list(validator)
    if len(validated) != 1 + len(body):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"migration row-count mismatch for {csv_path.name}: "
            f"expected {1 + len(body)}, got {len(validated)}"
        )

    tmp.replace(csv_path)
    return (len(body), len(body), False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "results_dir",
        help="Path to POLYMER_DATA/RESULTS (or equivalent) directory",
    )
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    if not results_dir.is_dir():
        print(f"[FATAL] not a directory: {results_dir}", file=sys.stderr)
        return 2

    sentinel_path = results_dir / SENTINEL
    if sentinel_path.exists():
        try:
            existing = json.loads(sentinel_path.read_text())
        except Exception:
            existing = {"schema_version": "unknown"}
        migrated_files = set(existing.get("files") or [])
        if existing.get("schema_version") == SCHEMA_VERSION and set(TARGET_FILES).issubset(
            migrated_files
        ):
            print(
                f"[SKIP] sentinel already exists at {sentinel_path}; "
                f"schema_version={existing.get('schema_version')}"
            )
            return 0
        print(
            f"[INFO] existing sentinel at {sentinel_path} is incomplete/stale "
            f"(schema_version={existing.get('schema_version')}); migrating missing v2 targets"
        )

    row_counts_before: dict[str, int] = {}
    row_counts_after: dict[str, int] = {}

    # Create missing files
    missing = [f for f in TARGET_FILES if not (results_dir / f).exists()]
    for fname in missing:
        try:
            _create_with_canonical_header(results_dir / fname)
        except Exception as exc:
            print(
                f"[FATAL] could not create missing {fname}: {exc}",
                file=sys.stderr,
            )
            print(
                "[FATAL] aborting without writing sentinel. Writers will "
                "continue to refuse shared writes until this is resolved.",
                file=sys.stderr,
            )
            return 1
        print(f"[OK] {fname}: missing — created with canonical header")

    # Update each file and stop at the first error
    for fname in TARGET_FILES:
        csv_path = results_dir / fname
        try:
            before, after, already = _migrate_single(csv_path)
        except Exception as exc:
            print(
                f"[FATAL] migration failed for {csv_path.name}: {exc}",
                file=sys.stderr,
            )
            print(
                "[FATAL] aborting without writing sentinel. "
                "Production writers will continue to refuse shared writes.",
                file=sys.stderr,
            )
            return 1
        if already:
            print(f"[OK] {fname}: already migrated ({before} rows)")
        else:
            print(f"[OK] {fname}: migrated {before} legacy rows")
        row_counts_before[fname] = before
        row_counts_after[fname] = after

    # Write the marker file last
    payload = {
        "schema_version": SCHEMA_VERSION,
        "migrated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "files": TARGET_FILES,
        "row_counts_before": row_counts_before,
        "row_counts_after": row_counts_after,
    }
    sentinel_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] sentinel written: {sentinel_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
