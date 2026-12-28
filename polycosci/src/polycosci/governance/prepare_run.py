"""Choose the library of a run and write the request for the grant.

The library is PI1M, or the polymers in the file given with ``--candidates``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

from .adapters_local import build_candidate
from .contracts import CandidateRecord, ClaimLadder, ClaimSpec
from .loop_grant import eligible_set_hash
from .mcp_stdio_main import derive_pi1m_eligible

# Source name of uploaded polymers
UPLOADED_SOURCE = "uploaded"


def _rows_from_candidate_file(path: Path) -> list[tuple[int, str, str]]:
    """Read ``(row, smiles, source)`` from a file."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    rows: list[tuple[int, str, str]] = []

    if suffix == ".csv":
        reader = csv.DictReader(text.splitlines())
        fields = reader.fieldnames or []
        col = next((c for c in fields if str(c).strip().lower() == "smiles"), None)
        if col is None:
            raise ValueError(
                f"candidate CSV {path.name} has no 'smiles' column (columns: {fields})"
            )
        for record in reader:
            raw = record.get(col)
            smiles = "" if raw is None else str(raw).strip()
            # Line number in the file
            rows.append((reader.line_num, smiles, UPLOADED_SOURCE))
        return rows

    if suffix in (".json", ".jsonl"):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(
                f"candidate JSON {path.name} must be a LIST of strings or "
                f"{{'smiles','source'?}} objects, got {type(data).__name__}"
            )
        for i, item in enumerate(data, start=1):
            if isinstance(item, str):
                rows.append((i, item.strip(), UPLOADED_SOURCE))
            elif isinstance(item, dict):
                raw = item.get("smiles")
                smiles = "" if raw is None else str(raw).strip()
                source = str(item.get("source", UPLOADED_SOURCE))
                rows.append((i, smiles, source))
            else:
                raise ValueError(
                    f"candidate JSON {path.name} row {i}: expected a string or an "
                    f"object, got {type(item).__name__}: {item!r}"
                )
        return rows

    if suffix in (".txt", ".smi"):
        for i, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue  # empty line
            parts = stripped.split()
            smiles = parts[0]
            source = parts[1] if len(parts) > 1 else UPLOADED_SOURCE
            rows.append((i, smiles, source))
        return rows

    raise ValueError(
        f"unsupported candidate file type {path.suffix!r}: expected "
        ".csv, .json, .jsonl, .txt, or .smi"
    )


def load_candidate_file(path: str | Path) -> list[CandidateRecord]:
    """Load polymers from a file and check them."""
    p = Path(path)
    rows = _rows_from_candidate_file(p)

    records: list[CandidateRecord] = []
    seen: set[str] = set()
    for index1, smiles, source in rows:
        if not smiles:
            raise ValueError(
                f"candidate file {p.name} row {index1}: empty SMILES "
                "(refusing to silently drop it)"
            )
        try:
            cand = build_candidate(smiles, source=source)
        except ValueError as exc:
            raise ValueError(
                f"candidate file {p.name} row {index1}: invalid SMILES {smiles!r} "
                f"(RDKit could not parse it): {exc}"
            ) from exc
        if cand.canonical_smiles in seen:
            continue  # same polymer again
        seen.add(cand.canonical_smiles)
        records.append(cand)

    if not records:
        raise ValueError(
            f"candidate file {p.name} produced ZERO usable candidates (after dedup)"
        )
    return records


def build_grant_request(
    claim_spec: ClaimSpec | None,
    eligible: list,
    *,
    claim_ladder: ClaimLadder | None = None,
    budget_cap: int,
    max_rounds: int,
    arena_label: str,
    approver: str,
    nonce: str,
    no_progress_patience: int | None = None,
) -> tuple[dict, str, int]:
    """Build the request with the hash of the library."""
    if (claim_spec is None) == (claim_ladder is None):
        raise ValueError(
            "provide EXACTLY ONE of claim_spec or claim_ladder for the grant request"
        )
    hashes = [c.candidate_hash for c in eligible]
    set_hash = eligible_set_hash(hashes)
    # Hash of the eligibility report
    report_hash = hashlib.sha256(
        f"pi1m_leakage_excluded:{len(hashes)}:{set_hash}".encode()
    ).hexdigest()
    objective_key, objective_value = (
        ("claim_ladder", json.loads(claim_ladder.model_dump_json()))
        if claim_ladder is not None
        else ("claim_spec", json.loads(claim_spec.model_dump_json()))
    )
    request: dict[str, Any] = {
        objective_key: objective_value,
        "eligibility_report_hash": report_hash,
        "eligible_candidate_set_hash": set_hash,
        "budget_cap": budget_cap,
        "max_rounds": max_rounds,
        "arena_label": arena_label,
        "approver": approver,
        "nonce": nonce,
        "approved": True,
    }
    if no_progress_patience is not None:
        request["no_progress_patience"] = no_progress_patience
    return request, set_hash, len(hashes)


def main(argv: list[str] | None = None, *, env: Mapping[str, str] | None = None) -> int:
    env = env if env is not None else os.environ
    parser = argparse.ArgumentParser(
        prog="prepare_run",
        description="derive the full-PI1M eligible universe -> a signable LoopGrant request",
    )
    parser.add_argument(
        "--claim-spec",
        default=None,
        help="path to the ClaimSpec JSON (the discovery target); EXACTLY ONE of "
        "--claim-spec / --claim-ladder",
    )
    parser.add_argument(
        "--claim-ladder",
        default=None,
        help="path to a ClaimLadder JSON (ordered targets, each harder than the one "
        "before); EXACTLY ONE of --claim-spec / --claim-ladder",
    )
    parser.add_argument("--budget-cap", type=int, required=True, help="max real MD jobs the grant authorizes")
    parser.add_argument("--max-rounds", type=int, required=True, help="max autonomous loop rounds")
    parser.add_argument("--approver", required=True, help="name of the person who signs the grant")
    parser.add_argument("--nonce", required=True, help="a unique string for this grant")
    parser.add_argument("--arena-label", default="pilot")
    parser.add_argument("--no-progress-patience", type=int, default=None)
    parser.add_argument(
        "--candidates",
        default=None,
        help=(
            "path to your own candidate set (.csv/.json/.jsonl/.txt/.smi) to use as "
            "the eligible universe INSTEAD of deriving from PI1M; also writes eligible_universe.json "
            "(for $POLYCOSCI_ELIGIBLE_UNIVERSE) + candidate_records.json (forward verbatim to "
            "adept_submit / freeze). SOURCE PROVENANCE: a bare SMILES row is badged "
            "source:'uploaded', which CHANGES the candidate_hash of a record that came from "
            "another surface. To "
            "preserve it, name the source per row — a .json list of the generate/gnn_screen "
            "record objects VERBATIM (extra keys ignored, 'source' honored), or "
            "'<smiles> <source>' two-column .smi/.txt lines"
        ),
    )
    parser.add_argument("--out-dir", required=True, help="directory to write grant_request.json + claim_spec.json")
    args = parser.parse_args(argv)

    if (args.claim_spec is None) == (args.claim_ladder is None):
        print(
            "[prepare-run] provide EXACTLY ONE of --claim-spec or --claim-ladder",
            file=sys.stderr,
        )
        return 2
    spec: ClaimSpec | None = None
    ladder: ClaimLadder | None = None
    if args.claim_ladder is not None:
        try:
            ladder = ClaimLadder.model_validate(
                json.loads(Path(args.claim_ladder).read_text(encoding="utf-8"))
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[prepare-run] invalid --claim-ladder {args.claim_ladder}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
    else:
        try:
            spec = ClaimSpec.model_validate(
                json.loads(Path(args.claim_spec).read_text(encoding="utf-8"))
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[prepare-run] invalid --claim-spec {args.claim_spec}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    if args.candidates is not None:
        # Polymers from the user's file
        try:
            eligible = load_candidate_file(args.candidates)
        except Exception as exc:  # noqa: BLE001
            print(f"[prepare-run] could not load --candidates {args.candidates}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            # Polymers from PI1M
            eligible = derive_pi1m_eligible(env, use_cache=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[prepare-run] could not derive the PI1M eligible universe: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    request, set_hash, n_eligible = build_grant_request(
        spec,
        eligible,
        claim_ladder=ladder,
        budget_cap=args.budget_cap,
        max_rounds=args.max_rounds,
        arena_label=args.arena_label,
        approver=args.approver,
        nonce=args.nonce,
        no_progress_patience=args.no_progress_patience,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "grant_request.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
    if ladder is not None:
        # For $POLYCOSCI_CLAIM_LADDER
        (out / "claim_ladder.json").write_text(
            ladder.model_dump_json(indent=2), encoding="utf-8"
        )
    else:
        (out / "claim_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    source_desc = (
        f"your file {Path(args.candidates).name}"
        if args.candidates is not None
        else "PI1M"
    )
    print(
        f"[prepare-run] committed {n_eligible} eligible candidates ({source_desc}); "
        f"eligible_set_hash={set_hash}",
        file=sys.stderr,
    )
    objective_file = "claim_ladder.json" if ladder is not None else "claim_spec.json"
    print(
        f"[prepare-run] wrote {out / 'grant_request.json'} + {out / objective_file}",
        file=sys.stderr,
    )

    if args.candidates is not None:
        # For $POLYCOSCI_ELIGIBLE_UNIVERSE
        universe_rows = [
            {"smiles": r.canonical_smiles, "source": r.source} for r in eligible
        ]
        universe_path = out / "eligible_universe.json"
        universe_path.write_text(json.dumps(universe_rows, indent=2), encoding="utf-8")
        print(
            f"[prepare-run] wrote {universe_path} ({len(universe_rows)} rows) for "
            "$POLYCOSCI_ELIGIBLE_UNIVERSE",
            file=sys.stderr,
        )
        # The same polymers as full records, for adept_submit
        records_path = out / "candidate_records.json"
        records_path.write_text(
            json.dumps([r.model_dump() for r in eligible], indent=2), encoding="utf-8"
        )
        print(
            f"[prepare-run] wrote {records_path} ({len(eligible)} records) — forward VERBATIM "
            "as candidate_records to adept_submit / freeze",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
