"""Reads ADEPT output files."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_adept_result_csv(
    csv_path: str, pid: str, value_column: str
) -> tuple[float | None, float | None]:
    """Read ``(value, std)`` of a polymer from an ADEPT result file."""
    path = Path(csv_path)
    if not path.exists():
        return None, None

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None, None

    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        return None, None

    # Column names, ignoring case
    lower_map: dict[str, str] = {f.strip().lower(): f for f in reader.fieldnames}

    pid_key = lower_map.get("pid")
    if pid_key is None:
        return None, None

    # Find the value column
    val_key: str | None = None
    for candidate in (value_column, value_column.lower(), value_column.upper()):
        if candidate in reader.fieldnames:
            val_key = candidate
            break
    if val_key is None:
        # Otherwise the first column that is not PID or SMILES
        for f in reader.fieldnames:
            if f.strip().lower() not in ("pid", "smiles"):
                val_key = f
                break
    if val_key is None:
        return None, None

    # Column with the standard deviation
    std_key: str | None = None
    for candidate in ("STD", "std", "Std"):
        if candidate in reader.fieldnames:
            std_key = candidate
            break

    for row in reader:
        row_pid = (row.get(pid_key) or "").strip()
        if row_pid != pid:
            continue

        raw_val = (row.get(val_key) or "").strip()
        match = FLOAT_RE.search(raw_val)
        value = float(match.group(0)) if match else None

        std_val: float | None = None
        if std_key is not None:
            raw_std = (row.get(std_key) or "").strip()
            m = FLOAT_RE.search(raw_std)
            std_val = float(m.group(0)) if m else None

        return value, std_val

    return None, None


@dataclass(frozen=True)
class TgResult:
    """A Tg value and its fit."""

    tg_mean: float | None
    tg_std: float | None
    tg_values: tuple[float, ...] = ()
    within_range: bool = True


def extract_tg_from_density_curve(
    temperatures: NDArray[np.floating],
    densities: NDArray[np.floating],
    *,
    n_fit_points_list: list[int] | None = None,
    rough_tg: float | None = None,
    range_tolerance: float = 150.0,
) -> TgResult:
    """Fit two lines to a temperature-density curve; Tg is where they cross."""
    if n_fit_points_list is None:
        n_fit_points_list = [5, 6, 7, 8]

    temps = np.asarray(temperatures, dtype=np.float64)
    dens = np.asarray(densities, dtype=np.float64)

    if temps.shape != dens.shape or temps.ndim != 1:
        raise ValueError(
            "temperatures and densities must be 1-D arrays of equal length"
        )

    n_points = len(temps)
    if n_points < 4:
        return TgResult(tg_mean=None, tg_std=None)

    # Sort by temperature
    order = np.argsort(temps)
    temps = temps[order]
    dens = dens[order]

    max_fit = n_points // 2
    valid_n = [n for n in n_fit_points_list if 1 <= n <= max_fit]
    if not valid_n:
        return TgResult(tg_mean=None, tg_std=None)

    tg_values: list[float] = []
    for n in valid_n:
        low_idx = np.arange(n)
        high_idx = np.arange(n_points - n, n_points)

        sl_low, ic_low, *_ = stats.linregress(temps[low_idx], dens[low_idx])
        sl_hi, ic_hi, *_ = stats.linregress(temps[high_idx], dens[high_idx])

        denom = sl_low - sl_hi
        if abs(denom) < 1e-12:
            # parallel lines
            continue

        tg = (ic_hi - ic_low) / denom
        tg_values.append(float(tg))

    if not tg_values:
        return TgResult(tg_mean=None, tg_std=None)

    tg_arr = np.array(tg_values)
    tg_mean = float(np.mean(tg_arr))
    tg_std = float(np.std(tg_arr, ddof=0))

    # Tg must lie inside the data range
    within_range = True
    if rough_tg is not None:
        lower = rough_tg - range_tolerance
        upper = rough_tg + range_tolerance
        all_within = bool(np.all((tg_arr >= lower) & (tg_arr <= upper)))
        mean_within = lower <= tg_mean <= upper
        within_range = all_within and mean_within

    return TgResult(
        tg_mean=round(tg_mean, 2),
        tg_std=round(tg_std, 2),
        tg_values=tuple(round(v, 2) for v in tg_values),
        within_range=within_range,
    )
