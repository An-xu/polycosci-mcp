"""Inference entry point for the PolyGraphMT package."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PYGDataLoader

from .data_builder import TargetScaler, featurize_smiles
from .model import build_model
from .utils import apply_inverse_transform, apply_post_scale, to_device


# =================================================
# Utilities
# =================================================
def _read_smiles_from_args(
    input_csv: Optional[str], smiles: Optional[str]
) -> List[str]:
    if input_csv:
        df = pd.read_csv(input_csv)
        smiles_col = next((c for c in df.columns if c.lower() == "smiles"), None)
        if smiles_col is None:
            raise ValueError(f"{input_csv} must have a 'smiles' column.")
        return [s for s in df[smiles_col].astype(str).tolist() if s.strip()]
    if smiles:
        return [s.strip() for s in smiles.split(",") if s.strip()]
    raise ValueError("Provide either --input_csv or --smiles.")


def _safe_torch_load(path: Path, *, map_location):
    """Load trusted tensor dictionaries without enabling arbitrary pickle globals."""
    return _load_once(path, path.stat().st_mtime_ns, map_location)


@lru_cache(maxsize=16)
def _load_once(path: Path, modified: int, map_location):
    """Read a file once; ``modified`` is its time stamp, so a changed file is read again."""
    return torch.load(path, map_location=map_location, weights_only=True)


# Fidelity names of released checkpoints that do not store them
KNOWN_FIDELITY_OVERRIDES: dict[str, List[str]] = {
    "thermal_model_137": ["exp", "md", "gc"],
    "tc_single_model_2023": ["exp", "md"],
    "tg_single_model_42": ["exp", "md"],
    "g2_model_42": ["exp", "dft", "md", "gc"],
}


def resolve_fid_names(
    *,
    ckpt_fid_names: Optional[Sequence[str]],
    requested_fidelities: Sequence[str],
    ckpt_num_fids: int,
    ckpt_stem: Optional[str] = None,
) -> List[str]:
    """Return the fidelity name of each row of ``fid_embed``.

    The names come from the first source that fits: the names stored in the checkpoint, the
    known names of a released checkpoint, or the requested fidelities if their number is the
    same. If no source fits, it raises an error.
    """
    # a. Names stored in the checkpoint
    if (
        isinstance(ckpt_fid_names, (list, tuple))
        and len(ckpt_fid_names) == ckpt_num_fids
    ):
        return [str(f) for f in ckpt_fid_names]

    # b. Known names of a released checkpoint
    if ckpt_stem is not None and ckpt_stem in KNOWN_FIDELITY_OVERRIDES:
        override = KNOWN_FIDELITY_OVERRIDES[ckpt_stem]
        if len(override) != ckpt_num_fids:
            raise ValueError(
                f"KNOWN_FIDELITY_OVERRIDES['{ckpt_stem}']={override} has length "
                f"{len(override)} but checkpoint has {ckpt_num_fids} fidelity "
                "embedding rows; override is stale."
            )
        return list(override)

    # c. The requested fidelities, if their number is the same
    if len(requested_fidelities) == ckpt_num_fids:
        return [str(f) for f in requested_fidelities[:ckpt_num_fids]]

    # d. No source fits
    raise ValueError(
        "Cannot determine the compacted fidelity-name order for checkpoint "
        f"stem={ckpt_stem!r}: requested fidelities "
        f"{list(requested_fidelities)} (n={len(requested_fidelities)}) do not "
        f"match the {ckpt_num_fids} fid_embed rows, no 'fid_names' was saved in "
        "the checkpoint, and no validated override exists. Pass an explicit "
        "integer --fidelity <index>, or re-save the checkpoint with the "
        "compacted 'fid_names' list (see train.py)."
    )


def _resolve_fid_index(
    fid_names: Sequence[str], arg_fid: Optional[str]
) -> Tuple[int, str]:
    if not fid_names:
        return 0, "exp"

    if arg_fid is None or arg_fid == "":
        return 0, fid_names[0]

    arg = arg_fid.strip().lower()
    if arg.isdigit():
        i = int(arg)
        if not (0 <= i < len(fid_names)):
            raise ValueError(f"--fidelity index {i} out of range")
        return i, fid_names[i]

    fid_lc = [f.lower() for f in fid_names]
    if arg not in fid_lc:
        raise ValueError(
            f"--fidelity '{arg_fid}' not in trained fidelities: {fid_names}"
        )
    i = fid_lc.index(arg)
    return i, fid_names[i]


def _make_inference_dataset(
    smiles_list: List[str], T: int, fid_idx: int, fid_name: str
):
    data_list = []
    for s in smiles_list:
        try:
            x, edge_index, edge_attr = featurize_smiles(s)
        except Exception as e:
            print(f"[warn] RDKit failed for {s}: {e}")
            continue

        d = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.zeros(1, T),
            y_mask=torch.zeros(1, T, dtype=torch.bool),
            fid_idx=torch.tensor([fid_idx], dtype=torch.long),
        )
        d.smiles = s
        d.fid_str = fid_name
        data_list.append(d)
    return data_list


def _load_scaler_compat(path: Path) -> TargetScaler:
    blob = _safe_torch_load(path, map_location="cpu")
    if not isinstance(blob, dict):
        raise RuntimeError("Unrecognized target_scaler format.")

    if "mean" not in blob or "std" not in blob:
        raise RuntimeError("Unrecognized target_scaler format.")

    ts = TargetScaler(
        transforms=blob.get("transforms", None),
        eps=blob.get("eps", None),
    )
    ts.load_state_dict(
        {
            "mean": blob["mean"].float(),
            "std": blob["std"].float(),
            "transforms": blob.get("transforms", ts.transforms),
            "eps": blob.get("eps", ts.eps),
        }
    )
    ts.targets = [str(t) for t in blob.get("targets", [])]
    return ts


def _resolve_artifact_paths(
    run_dir: Optional[str],
    ckpt_path: Optional[str],
    scaler_path: Optional[str],
) -> tuple[Path, Path, Optional[Path]]:
    if run_dir is not None:
        if ckpt_path is not None or scaler_path is not None:
            raise ValueError(
                "Use either --run_dir or the explicit --ckpt_path/--scaler_path pair."
            )
        resolved_run_dir = Path(run_dir)
        return (
            resolved_run_dir / "best.pt",
            resolved_run_dir / "target_scaler.pt",
            resolved_run_dir,
        )

    if ckpt_path is None or scaler_path is None:
        raise ValueError("Provide --run_dir or both --ckpt_path and --scaler_path.")

    return Path(ckpt_path), Path(scaler_path), None


@lru_cache(maxsize=16)
def _load_model(
    ckpt_path: Path,
    modified: int,
    device: torch.device,
    *,
    in_dim_node: int,
    in_dim_edge: int,
    task_names: Tuple[str, ...],
    num_fids: int,
):
    """Build a trained model once, and again when its file has changed."""
    ckpt = _safe_torch_load(ckpt_path, map_location=device)
    train_args = ckpt.get("args", {})
    model = build_model(
        in_dim_node=in_dim_node,
        in_dim_edge=in_dim_edge,
        task_names=list(task_names),
        num_fids=num_fids,
        gnn_type=train_args.get("gnn_type", "gine"),
        gnn_emb_dim=train_args.get("gnn_emb_dim", 256),
        gnn_layers=train_args.get("gnn_layers", 5),
        gnn_norm=train_args.get("gnn_norm", "batch"),
        gnn_readout=train_args.get("gnn_readout", "mean"),
        gnn_act=train_args.get("gnn_act", "relu"),
        gnn_dropout=train_args.get("gnn_dropout", 0.0),
        gnn_residual=train_args.get("gnn_residual", True),
        fid_emb_dim=train_args.get("fid_emb_dim", 64),
        use_film=train_args.get("use_film", True),
        use_task_embed=train_args.get("use_task_embed", True),
        task_emb_dim=train_args.get("task_emb_dim", 32),
        head_hidden=train_args.get("head_hidden", 512),
        head_depth=train_args.get("head_depth", 2),
        head_act=train_args.get("head_act", "relu"),
        head_dropout=train_args.get("head_dropout", 0.0),
        heteroscedastic=train_args.get("heteroscedastic", False),
        fid_emb_l2=0.0,
        task_emb_l2=0.0,
        use_task_uncertainty=train_args.get("task_uncertainty", False),
    ).to(device)

    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval()


def predict_from_artifacts(
    *,
    ckpt_path: Path,
    scaler_path: Path,
    input_csv: Optional[str] = None,
    smiles: Optional[str] = None,
    fidelity: Optional[str] = None,
    batch_size: int = 256,
    device_name: str = "cuda",
) -> pd.DataFrame:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Missing scaler: {scaler_path}")

    device = torch.device(
        device_name if device_name == "cuda" and torch.cuda.is_available() else "cpu"
    )

    ckpt = _safe_torch_load(ckpt_path, map_location=device)
    if not isinstance(ckpt, dict):
        raise RuntimeError("Unrecognized checkpoint format.")
    state_dict = ckpt["model"]
    train_args = ckpt.get("args", {})

    scaler = _load_scaler_compat(scaler_path)

    task_names = list(getattr(scaler, "targets", []))
    if not task_names:
        raise RuntimeError("Could not infer task names from scaler.")
    num_tasks = len(task_names)

    if "fid_embed.weight" in state_dict:
        ckpt_num_fids = state_dict["fid_embed.weight"].shape[0]
    else:
        ckpt_num_fids = 1

    num_fids = ckpt_num_fids

    if ckpt_num_fids == 1:
        # One fidelity: use its stored name or its known name
        saved = ckpt.get("fid_names")
        override = KNOWN_FIDELITY_OVERRIDES.get(ckpt_path.stem)
        if isinstance(saved, (list, tuple)) and len(saved) == 1:
            one = [str(saved[0])]
        elif override is not None:
            if len(override) != 1:
                raise ValueError(
                    f"KNOWN_FIDELITY_OVERRIDES['{ckpt_path.stem}']={override} has "
                    f"length {len(override)} but the checkpoint has 1 fid_embed "
                    "row; override is stale."
                )
            one = [str(override[0])]
        else:
            raise ValueError(
                "Cannot determine the fidelity label for one-row checkpoint "
                f"{ckpt_path.stem!r}: no saved fid_names and no validated override."
            )
        fid_idx, fid_name = _resolve_fid_index(one, fidelity)
    else:
        raw_names = list(train_args.get("fidelities", []))
        ckpt_fid_names = ckpt.get("fid_names")
        if fidelity is not None and fidelity.strip().isdigit():
            # An integer --fidelity is used as an index; the names are only a label
            try:
                fid_names = resolve_fid_names(
                    ckpt_fid_names=ckpt_fid_names,
                    requested_fidelities=raw_names,
                    ckpt_num_fids=ckpt_num_fids,
                    ckpt_stem=ckpt_path.stem,
                )
            except ValueError:
                fid_names = [f"fid{i}" for i in range(ckpt_num_fids)]
        else:
            fid_names = resolve_fid_names(
                ckpt_fid_names=ckpt_fid_names,
                requested_fidelities=raw_names,
                ckpt_num_fids=ckpt_num_fids,
                ckpt_stem=ckpt_path.stem,
            )
        fid_idx, fid_name = _resolve_fid_index(fid_names, fidelity)

    smiles_list = _read_smiles_from_args(input_csv, smiles)
    if not smiles_list:
        raise RuntimeError("No valid SMILES provided.")

    # Take the feature sizes from the first SMILES that can be read
    x0 = e0 = None
    probe_err: Exception | None = None
    for s in smiles_list:
        try:
            x0, _, e0 = featurize_smiles(s)
            break
        except Exception as e:  # noqa: PERF203
            probe_err = e
    if x0 is None or e0 is None:
        raise RuntimeError(f"No featurizable SMILES in input (last error: {probe_err})")

    model = _load_model(
        ckpt_path,
        ckpt_path.stat().st_mtime_ns,
        device,
        in_dim_node=x0.shape[1],
        in_dim_edge=e0.shape[1],
        task_names=tuple(task_names),
        num_fids=num_fids,
    )

    data_list = _make_inference_dataset(
        smiles_list, T=num_tasks, fid_idx=fid_idx, fid_name=fid_name
    )
    loader = PYGDataLoader(
        data_list,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(batch)
            pred_n = out["pred"]
            pred = apply_post_scale(
                apply_inverse_transform(pred_n, scaler),
                task_names,
            ).cpu()

            smiles_b = list(batch.smiles)
            for i in range(pred.shape[0]):
                row = {"smiles": smiles_b[i], "fid": fid_name}
                for t, name in enumerate(task_names):
                    row[f"pred_{name}"] = float(pred[i, t])
                rows.append(row)

    return pd.DataFrame(rows)


# =================================================
# Argparser
# =================================================
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Unified predictor (single + multitask)")
    p.add_argument("--run_dir", default=None)
    p.add_argument("--ckpt_path", default=None)
    p.add_argument("--scaler_path", default=None)
    p.add_argument("--input_csv", default=None)
    p.add_argument("--smiles", default=None)
    p.add_argument("--fidelity", default=None)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--out_csv", default=None)
    return p


# =================================================
# Main
# =================================================
def main():
    args = build_argparser().parse_args()

    ckpt_path, scaler_path, run_dir = _resolve_artifact_paths(
        args.run_dir, args.ckpt_path, args.scaler_path
    )

    df = predict_from_artifacts(
        ckpt_path=ckpt_path,
        scaler_path=scaler_path,
        input_csv=args.input_csv,
        smiles=args.smiles,
        fidelity=args.fidelity,
        batch_size=args.batch_size,
        device_name=args.device,
    )

    default_dir = run_dir if run_dir is not None else ckpt_path.parent
    out_csv = (
        Path(args.out_csv) if args.out_csv else (default_dir / "predictions_new.csv")
    )
    df.to_csv(out_csv, index=False)

    print(f"[done] wrote {len(df)} rows → {out_csv}")


if __name__ == "__main__":
    main()
