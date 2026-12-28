"""Runs PolyGraphMT predictions."""

from __future__ import annotations

import hashlib
import logging
import random
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Hash of each model file
_SHA256_CACHE: dict[str, str] = {}


def _file_sha256(path: str | Path) -> str:
    """sha256 hash of a file."""
    key = str(Path(path).resolve())
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(key, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_CACHE[key] = digest
    return digest


def _validate_smiles_batch(smiles_list: list[str]) -> None:
    """Refuse SMILES with characters that break the input format."""
    for s in smiles_list:
        if not isinstance(s, str) or not s:
            raise ValueError(f"empty/non-string SMILES in batch: {s!r}")
        if "," in s:
            raise ValueError(
                f"SMILES contains a comma (breaks the joined predict batch): {s!r}"
            )
        if s != s.strip():
            raise ValueError(
                f"SMILES has leading/trailing whitespace (breaks result keying): {s!r}"
            )

# Whether PolyGraphMT can be imported
_POLYGRAPHMT_AVAILABLE: bool = False
_predict_from_artifacts: Any = None


def _try_import_polygraphmt(src_dir: str | None = None) -> bool:
    """Import PolyGraphMT, from ``src_dir`` if given."""
    global _POLYGRAPHMT_AVAILABLE, _predict_from_artifacts
    if _POLYGRAPHMT_AVAILABLE:
        return True

    if src_dir is not None:
        resolved = str(Path(src_dir).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)

    try:
        from polygraphmt.predict import predict_from_artifacts as _pfa
        _predict_from_artifacts = _pfa
        _POLYGRAPHMT_AVAILABLE = True
        return True
    except ImportError:
        return False


# Try the installed package
_try_import_polygraphmt()


class PolyGraphMTScreener:
    """Predicts properties with PolyGraphMT."""

    def __init__(self, config: dict) -> None:
        # Import from the folder in the config
        src_dir = config.get("src_dir")
        if not _POLYGRAPHMT_AVAILABLE and src_dir:
            _try_import_polygraphmt(src_dir)
        if not _POLYGRAPHMT_AVAILABLE:
            raise ImportError(
                "PolyGraphMT is not installed. Either pip install it or set "
                "polygraphmt.src_dir in config to point to external/PolyGraphMT/src/"
            )
        model_dir = config.get("model_dir")
        if model_dir is not None:
            self._model_dir = Path(model_dir)
        else:
            self._model_dir = None
        self._device: str = config.get("device", "cpu")
        self._default_targets: list[str] = config.get("targets", ["tc", "tg"])
        self._default_fidelity: str = config.get("fidelity", "exp")
        # Model files used in the last call, for each target
        self.last_artifact_meta: dict[str, dict[str, str]] = {}

    def _resolve_artifact_paths(
        self, target: str
    ) -> tuple[Path, Path]:
        """Find the model and scaler files of a property."""
        if self._model_dir is None:
            raise ValueError(
                "model_dir not configured. Set polygraphmt.model_dir in config."
            )

        import json

        map_path = self._model_dir / "best_model_map.json"
        if not map_path.exists():
            raise FileNotFoundError(f"best_model_map.json not found in {self._model_dir}")

        model_map = json.loads(map_path.read_text())
        entry = model_map.get(target)
        if entry is None:
            raise FileNotFoundError(
                f"Target '{target}' not found in best_model_map.json"
            )

        family = entry.get("family", "single")
        task_group = entry.get("task", target)

        if family == "multitask":
            subdir = self._model_dir / "multitask_models"
            ckpt = self._find_exact(subdir, f"{task_group}_model")
            scaler = self._find_exact(subdir, f"{task_group}_scalar")
        else:
            subdir = self._model_dir / "single_models"
            ckpt = self._find_exact(subdir, f"{task_group}_single_model")
            scaler = self._find_exact(subdir, f"{task_group}_single_scalar")

        if ckpt is None or scaler is None:
            raise FileNotFoundError(
                f"Could not find artifacts for target={target!r} "
                f"(family={family}, task={task_group}) under {subdir}"
            )

        return ckpt, scaler

    @staticmethod
    def _find_exact(directory: Path, prefix: str) -> Path | None:
        """Find the .pt file whose name starts with *prefix*."""
        if not directory.exists():
            return None
        for p in sorted(directory.glob(f"{prefix}_*.pt")):
            return p
        # Also try prefix.pt
        candidate = directory / f"{prefix}.pt"
        if candidate.exists():
            return candidate
        return None

    def md_availability(
        self,
        targets: list[str],
        smiles_list: list[str] | None = None,
    ) -> dict[str, bool]:
        """Whether each model has an MD output."""
        assert _predict_from_artifacts is not None

        probe = smiles_list if smiles_list else ["*CC*"]
        probe_joined = ",".join(probe)
        result: dict[str, bool] = {}
        for target in targets:
            try:
                ckpt, scaler = self._resolve_artifact_paths(target)
            except FileNotFoundError:
                logger.warning("No artifacts for target=%s; MD unavailable", target)
                result[target] = False
                continue
            try:
                _predict_from_artifacts(
                    ckpt_path=ckpt,
                    scaler_path=scaler,
                    smiles=probe_joined,
                    fidelity="md",  # by name; the position differs between models
                    device_name=self._device,
                )
                result[target] = True
            except ValueError:
                # This model has no MD output
                result[target] = False
            except Exception:
                # Other errors count as not available
                logger.exception(
                    "MD-availability probe failed for target=%s (ckpt=%s)",
                    target,
                    ckpt,
                )
                result[target] = False
        return result

    def predict(
        self,
        smiles_list: list[str],
        targets: list[str] | None = None,
        fidelity: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Predict properties for a list of SMILES."""
        assert _predict_from_artifacts is not None

        _validate_smiles_batch(smiles_list)

        resolved_targets = targets or self._default_targets
        resolved_fidelity = fidelity or self._default_fidelity
        self.last_artifact_meta = {}

        # Predictions of all targets
        results: dict[str, dict[str, float]] = {s: {} for s in smiles_list}

        # Group the targets by model file
        artifact_groups: dict[tuple[str, str], list[str]] = {}
        for target in resolved_targets:
            try:
                ckpt, scaler = self._resolve_artifact_paths(target)
                key = (str(ckpt), str(scaler))
                artifact_groups.setdefault(key, []).append(target)
            except FileNotFoundError:
                logger.warning("No artifacts found for target=%s, skipping", target)

        if resolved_targets and not artifact_groups:
            raise RuntimeError(
                "no model artifacts resolved for ANY requested target "
                f"{resolved_targets}; refusing to return silently-empty "
                "predictions (check best_model_map.json / model_dir)"
            )

        smiles_joined = ",".join(smiles_list)

        failures: list[str] = []
        for (ckpt_str, scaler_str), group_targets in artifact_groups.items():
            try:
                df = _predict_from_artifacts(
                    ckpt_path=Path(ckpt_str),
                    scaler_path=Path(scaler_str),
                    smiles=smiles_joined,
                    fidelity=resolved_fidelity,
                    device_name=self._device,
                )
                # Columns of df: smiles, fid, pred_<task1>, pred_<task2>, ...
                missing_cols = [
                    t for t in group_targets if f"pred_{t}" not in df.columns
                ]
                if missing_cols:
                    raise ValueError(
                        f"checkpoint {ckpt_str} produced no pred_ column for "
                        f"target(s) {missing_cols}; its scaler targets do not "
                        "include the requested name(s)"
                    )
                for _, row in df.iterrows():
                    smi = row["smiles"]
                    if smi not in results:
                        logger.warning(
                            "prediction row keyed by unknown SMILES %r "
                            "(input/result key mismatch) — dropping it",
                            smi,
                        )
                        continue
                    for t in group_targets:
                        results[smi][t] = float(row[f"pred_{t}"])
                # Remember the model files
                meta = {
                    "ckpt_path": ckpt_str,
                    "ckpt_sha256": _file_sha256(ckpt_str),
                    "scaler_path": scaler_str,
                    "scaler_sha256": _file_sha256(scaler_str),
                    "fidelity": resolved_fidelity,
                }
                for t in group_targets:
                    self.last_artifact_meta[t] = dict(meta)
            except Exception:
                failures.append(ckpt_str)
                logger.exception(
                    "PolyGraphMT prediction failed for ckpt=%s, targets=%s",
                    ckpt_str,
                    group_targets,
                )

        if artifact_groups and len(failures) == len(artifact_groups):
            raise RuntimeError(
                "every PolyGraphMT artifact group failed to predict "
                f"({len(failures)} group(s): {failures}); refusing to return "
                "silently-empty results"
            )

        unpredicted = [s for s in smiles_list if not results[s]]
        if unpredicted:
            logger.warning(
                "%d/%d SMILES received no predictions (likely RDKit parse "
                "failures): %s",
                len(unpredicted),
                len(smiles_list),
                unpredicted[:5],
            )

        return results


class MockPolyGraphMTScreener:
    """Returns random predictions for tests."""

    def __init__(self, config: dict) -> None:
        self._default_targets: list[str] = config.get("targets", ["tc", "tg"])
        self._default_fidelity: str = config.get("fidelity", "exp")
        # Always empty here
        self.last_artifact_meta: dict[str, dict[str, str]] = {}

    # Realistic ranges for mock predictions: (mean, std)
    _MOCK_RANGES: dict[str, tuple[float, float]] = {
        "tc": (0.25, 0.08),
        "tg": (380.0, 60.0),
        "cp": (1500.0, 200.0),
        "rho": (1.15, 0.15),
        "dc": (3.5, 1.0),
        "ri": (1.55, 0.08),
        "visc": (0.9, 0.3),
        "bulk_modulus": (4.0, 1.5),
        "shear_modulus": (1.5, 0.5),
        "young_modulus": (3.5, 1.2),
        "homo": (-6.0, 0.8),
        "lumo": (-1.5, 0.6),
        "bandgap": (4.0, 1.0),
        "rg": (18.0, 4.0),
    }

    def predict(
        self,
        smiles_list: list[str],
        targets: list[str] | None = None,
        fidelity: str | None = None,
    ) -> dict[str, dict[str, float]]:
        resolved_targets = targets or self._default_targets
        results: dict[str, dict[str, float]] = {}

        for smi in smiles_list:
            # Seed from the SMILES
            seed = int(hashlib.sha256(smi.encode("utf-8")).hexdigest(), 16) % 2**32
            rng = random.Random(seed)
            preds: dict[str, float] = {}
            for t in resolved_targets:
                mean, std = self._MOCK_RANGES.get(t, (1.0, 0.2))
                preds[t] = round(rng.gauss(mean, std), 4)
            results[smi] = preds

        return results
