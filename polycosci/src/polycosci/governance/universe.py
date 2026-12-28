"""Loads the polymer library: the small demo pool or the full PI1M."""

from __future__ import annotations

import csv
import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

from .adapters_local import build_candidate
from .contracts import CandidateRecord

__all__ = [
    "DEFAULT_POOL_FILENAME",
    "PI1M_ENV_VAR",
    "default_pool_path",
    "load_universe",
    "load_universe_from_csv",
    "resolve_pi1m_path",
    "count_data_rows",
    "universe_checksum",
    "universe_source_label",
    "iter_universe_from_csv",
]

# Demo pool in polycosci/config/
DEFAULT_POOL_FILENAME = "polygraphmt_pool.csv"

# Environment variable with the path of PI1M.csv
PI1M_ENV_VAR = "POLYCOSCI_PI1M_CSV"

# Read size for hashing
_CHECKSUM_CHUNK_BYTES = 1024 * 1024

# Column names for the ID and the SMILES
_ID_KEYS = ("PID", "pid", "id", "ID", "candidate_id")
_SMILES_KEYS = ("SMILES", "smiles", "Smiles")


def default_pool_path() -> Path:
    """Path of the demo pool."""
    polycosci_root = Path(__file__).resolve().parents[3]
    return polycosci_root / "config" / DEFAULT_POOL_FILENAME


def _pick(row: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key]).strip()
    return None


def load_universe_from_csv(
    csv_path: str | Path,
    *,
    source: str = "PI1M",
) -> list[CandidateRecord]:
    """Load polymers from a ``PID,SMILES`` file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"universe CSV not found: {path}")

    records: list[CandidateRecord] = []
    seen: set[str] = set()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            smiles = _pick(row, _SMILES_KEYS)
            if smiles is None:
                continue
            candidate_id = _pick(row, _ID_KEYS)
            try:
                record = build_candidate(
                    smiles, source=source, candidate_id=candidate_id
                )
            except ValueError:
                # Skip SMILES that cannot be read
                continue
            if record.candidate_hash in seen:
                continue
            seen.add(record.candidate_hash)
            records.append(record)
    return records


def load_universe(
    csv_path: str | Path | None = None,
    *,
    source: str = "demo_pool",
) -> list[CandidateRecord]:
    """Load the library; the default is the demo pool."""
    path = Path(csv_path) if csv_path is not None else default_pool_path()
    return load_universe_from_csv(path, source=source)


# ---------------------------------------------------------------------
# Full PI1M
# ---------------------------------------------------------------------


def resolve_pi1m_path() -> Path | None:
    """Path of PI1M.csv, or ``None``."""
    raw = os.environ.get(PI1M_ENV_VAR)
    if not raw or not raw.strip():
        return None
    path = Path(raw).expanduser()
    return path if path.exists() else None


def count_data_rows(path: str | Path) -> int:
    """Number of data rows in a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"universe CSV not found: {p}")
    total = 0
    with open(p, newline="") as fh:
        for _ in fh:
            total += 1
    # Without the header
    return max(total - 1, 0)


def universe_checksum(path: str | Path) -> str:
    """sha256 hash of a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"universe CSV not found: {p}")
    digest = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHECKSUM_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def universe_source_label(path: str | Path, *, source: str = "PI1M") -> str:
    """Name of the library with its size and hash."""
    p = Path(path)
    rows = count_data_rows(p)
    sha = universe_checksum(p)
    return f"{source}: {rows:,} rows (sha256 {sha[:7]}…, {p})"


def iter_universe_from_csv(
    csv_path: str | Path,
    *,
    source: str = "PI1M",
    dedup: bool = True,
) -> Iterator[CandidateRecord]:
    """Read polymers from a large CSV file one by one."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"universe CSV not found: {path}")

    seen: set[str] = set()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            smiles = _pick(row, _SMILES_KEYS)
            if smiles is None:
                continue
            candidate_id = _pick(row, _ID_KEYS)
            try:
                record = build_candidate(
                    smiles, source=source, candidate_id=candidate_id
                )
            except ValueError:
                # Skip SMILES that cannot be read
                continue
            if dedup:
                if record.candidate_hash in seen:
                    continue
                seen.add(record.candidate_hash)
            yield record
