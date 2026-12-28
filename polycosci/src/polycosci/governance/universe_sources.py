"""Loads the library without the polymers of the training set."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

from .adapters_local import build_candidate
from .contracts import CandidateRecord
from .loop_demo import load_real_universe

__all__ = [
    "UniverseResult",
    "filter_eligible",
    "load_eligible_pi1m",
    "load_universe_from_excel",
]


class UniverseResult:
    """A library with its name and counts."""

    def __init__(
        self, candidates: list[CandidateRecord], *, source_label: str, stats: dict
    ) -> None:
        self.candidates = candidates
        self.source_label = source_label
        self.stats = stats

    def __len__(self) -> int:
        return len(self.candidates)


def filter_eligible(
    candidates: Iterable[CandidateRecord], *, training_set: Any | None = None
) -> tuple[list[CandidateRecord], dict]:
    """Remove training-set polymers and duplicates."""
    seen: set[str] = set()
    eligible: list[CandidateRecord] = []
    n_input = 0
    n_leak = 0
    n_dup = 0
    for c in candidates:
        n_input += 1
        if c.candidate_hash in seen:
            n_dup += 1
            continue
        if training_set is not None and training_set.contains(c.canonical_smiles):
            n_leak += 1
            continue
        seen.add(c.candidate_hash)
        eligible.append(c)
    stats = {
        "n_input": n_input,
        "n_eligible": len(eligible),
        "n_excluded_leakage": n_leak,
        "n_dropped_duplicate": n_dup,
    }
    return eligible, stats


def load_eligible_pi1m(
    *,
    training_set: Any | None = None,
    pi1m_cap: int | None = None,
    base_loader: Callable[..., tuple[list[CandidateRecord], str]] | None = None,
) -> UniverseResult:
    """Load PI1M, or the demo pool, without the training set."""
    loader = base_loader if base_loader is not None else load_real_universe
    universe, source = loader(pi1m_cap=pi1m_cap)
    eligible, stats = filter_eligible(universe, training_set=training_set)
    suffix = (
        "eligible (leakage-excluded)"
        if training_set is not None
        else "deduped (NO training set supplied -> leakage NOT excluded)"
    )
    return UniverseResult(eligible, source_label=f"{source} — {suffix}", stats=stats)


def _read_table(path: str | Path) -> Any:
    """Read an .xlsx, .xls, or .csv file."""
    import pandas as pd

    p = Path(path)
    # Read every cell as text and keep empty rows
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p, dtype=str, keep_default_na=False)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, dtype=str, keep_default_na=False, skip_blank_lines=False)
    raise ValueError(
        f"unsupported upload type {p.suffix!r}: expected .xlsx, .xls, or .csv"
    )


def _resolve_smiles_column(df: Any, smiles_column: str | None) -> str:
    """Find the SMILES column."""
    cols = [str(c) for c in df.columns]
    if smiles_column is not None:
        if smiles_column not in cols:
            raise ValueError(
                f"smiles_column {smiles_column!r} not found; columns are {cols}"
            )
        return smiles_column
    for c in cols:
        if c.strip().lower() == "smiles":
            return c
    if len(cols) == 1:
        return cols[0]
    raise ValueError(
        "could not find a SMILES column (no column named 'smiles' and >1 column); "
        f"pass smiles_column explicitly. Columns: {cols}"
    )


def load_universe_from_excel(
    path: str | Path,
    *,
    smiles_column: str | None = None,
    source: str = "excel_upload",
    training_set: Any | None = None,
    max_invalid_preview: int = 20,
) -> UniverseResult:
    """Load polymers from an .xlsx, .xls, or .csv file."""
    df = _read_table(path)
    col = _resolve_smiles_column(df, smiles_column)

    invalid: list[tuple[int, str, str]] = []
    records: list[CandidateRecord] = []
    seen: set[str] = set()
    n_dup = 0
    for i, raw in enumerate(df[col].tolist(), start=1):
        smiles = "" if raw is None else str(raw).strip()
        if not smiles or smiles.lower() == "nan":
            invalid.append((i, str(raw), "empty"))
            continue
        try:
            cand = build_candidate(smiles, source=source)
        except ValueError:
            invalid.append((i, smiles, "rdkit_invalid"))
            continue
        if cand.candidate_hash in seen:
            n_dup += 1
            continue
        seen.add(cand.candidate_hash)
        records.append(cand)

    if invalid:
        preview = "; ".join(
            f"row {i}: {val!r} ({why})" for i, val, why in invalid[:max_invalid_preview]
        )
        more = "" if len(invalid) <= max_invalid_preview else f" (+{len(invalid) - max_invalid_preview} more)"
        raise ValueError(
            f"{len(invalid)} invalid/empty SMILES row(s) in the upload column {col!r} — "
            f"fix or remove them (RDKit could not parse): {preview}{more}"
        )

    n_leak = 0
    if training_set is not None:
        kept: list[CandidateRecord] = []
        for c in records:
            if training_set.contains(c.canonical_smiles):
                n_leak += 1
                continue
            kept.append(c)
        records = kept

    if not records:
        raise ValueError(
            "the upload produced ZERO usable candidates "
            f"(after dedup{' + leakage exclusion' if training_set is not None else ''})"
        )

    stats = {
        "n_rows": int(len(df)),
        "n_valid": len(records) + n_leak,
        "n_excluded_leakage": n_leak,
        "n_dropped_duplicate": n_dup,
    }
    return UniverseResult(
        records,
        source_label=f"{source} ({len(records)} polymers from {Path(path).name})",
        stats=stats,
    )
