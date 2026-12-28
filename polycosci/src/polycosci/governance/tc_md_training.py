"""Loads the TC_MD training set of the GNN."""
from __future__ import annotations

import csv
import os
from pathlib import Path

from .adapters_local import InMemoryTrainingSet, RDKitScaffolder
from .arena import Scaffolder, build_training_scaffolds

__all__ = [
    "DEFAULT_TC_MD_CSV",
    "TC_MD_CSV_ENV",
    "resolve_tc_md_csv_path",
    "load_tc_md_smiles",
    "build_tc_md_training_set",
    "build_tc_md_training_scaffolds",
]

# Environment variable with the path of TC_MD.csv
TC_MD_CSV_ENV = "POLYCOSCI_TC_MD_CSV"

# Default path
DEFAULT_TC_MD_CSV = (
    Path(__file__).resolve().parents[4]
    / "external"
    / "PolyGraphMT"
    / "data"
    / "raw"
    / "TC_MD.csv"
)


def resolve_tc_md_csv_path() -> Path:
    """Path of TC_MD.csv."""
    if TC_MD_CSV_ENV in os.environ:
        raw = os.environ[TC_MD_CSV_ENV]
        path = Path(raw) if raw else None
        if path is None or not path.is_file():
            raise FileNotFoundError(
                f"{TC_MD_CSV_ENV} is set to {raw!r} which is not a readable file"
            )
        return path
    if DEFAULT_TC_MD_CSV.is_file():
        return DEFAULT_TC_MD_CSV
    raise FileNotFoundError(
        f"TC_MD labeled corpus not found at {DEFAULT_TC_MD_CSV}; set "
        f"{TC_MD_CSV_ENV} to its path"
    )


def load_tc_md_smiles(path: str | Path | None = None) -> list[str]:
    """Read the SMILES from TC_MD.csv."""
    csv_path = Path(path) if path is not None else resolve_tc_md_csv_path()
    if not csv_path.is_file():
        raise FileNotFoundError(f"TC_MD CSV not found: {csv_path}")
    smiles: list[str] = []
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # header
        for row in reader:
            if row and row[0].strip():
                smiles.append(row[0].strip())
    return smiles


def build_tc_md_training_set(
    path: str | Path | None = None,
) -> InMemoryTrainingSet:
    """Build the training set."""
    return InMemoryTrainingSet.from_smiles(load_tc_md_smiles(path))


def build_tc_md_training_scaffolds(
    path: str | Path | None = None,
    scaffolder: Scaffolder | None = None,
) -> frozenset[str]:
    """All scaffolds of the training set."""
    from polycosci.tools.smiles_validator import validate_smiles

    sc = scaffolder if scaffolder is not None else RDKitScaffolder()
    canonical: list[str] = []
    for raw in load_tc_md_smiles(path):
        result = validate_smiles(raw)
        if result.is_valid and result.canonical_smiles is not None:
            canonical.append(result.canonical_smiles)
    return build_training_scaffolds(canonical, sc)
