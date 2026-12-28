"""Sign the approval of a freeze.

Commands: ``python -m polycosci.governance.approval approve|show|verify``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .freeze import (
    FreezeArtifact,
    FreezeVerificationError,
    load_freeze_artifact,
    verify_freeze_artifact,
)
from .md_submission_gate import ApprovalRecord

__all__ = [
    "issue_approval",
    "approve_freeze_artifact",
    "approval_summary",
    "persist_approval",
    "load_approval",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def issue_approval(
    *,
    frozen_content_hash: str,
    approver: str,
    note: str | None = None,
    timestamp: str | None = None,
    approved: bool = True,
) -> ApprovalRecord:
    """Create an approval for one freeze."""
    if not approver or not approver.strip():
        raise ValueError("approver must be a non-empty identity")
    if not frozen_content_hash or not frozen_content_hash.strip():
        raise ValueError("frozen_content_hash must be non-empty")
    return ApprovalRecord(
        approved=approved,
        frozen_content_hash=frozen_content_hash,
        approver=approver,
        note=note,
        timestamp=timestamp if timestamp is not None else _utc_now_iso(),
    )


def approve_freeze_artifact(
    freeze: FreezeArtifact | str | Path,
    *,
    approver: str,
    note: str | None = None,
    expected_hash: str | None = None,
    timestamp: str | None = None,
    approved: bool = True,
) -> tuple[ApprovalRecord, FreezeArtifact]:
    """Check a freeze and create its approval."""
    artifact = (
        freeze if isinstance(freeze, FreezeArtifact) else load_freeze_artifact(freeze)
    )
    verify_freeze_artifact(artifact, expected_hash=expected_hash)
    record = issue_approval(
        frozen_content_hash=artifact.frozen_content_hash,
        approver=approver,
        note=note,
        timestamp=timestamp,
        approved=approved,
    )
    return record, artifact


def approval_summary(artifact: FreezeArtifact) -> dict:
    """What the approval would allow."""
    claim = artifact.claim_spec if isinstance(artifact.claim_spec, dict) else {}
    distinct: set[str] = set()
    arms = []
    for entry in artifact.arms:
        distinct.update(entry.candidate_hashes)
        arms.append(
            {
                "arm_name": entry.arm_name,
                "n_candidates": len(entry.candidate_hashes),
                "program_hash": entry.program_hash,
            }
        )
    return {
        "frozen_content_hash": artifact.frozen_content_hash,
        "claim_property": claim.get("property"),
        "claim_objective": claim.get("objective"),
        "arena_label": artifact.arena_label,
        "arms": arms,
        "total_candidates": len(distinct),
    }


def persist_approval(record: ApprovalRecord, path: str | Path) -> Path:
    """Save the approval as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(record.model_dump(), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return out


def load_approval(path: str | Path) -> ApprovalRecord:
    """Load an approval from JSON."""
    return ApprovalRecord.model_validate(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


def _print_summary(artifact: FreezeArtifact) -> None:
    s = approval_summary(artifact)
    print(f"  claim            : {s['claim_property']} ({s['claim_objective']})")
    print(f"  arena            : {s['arena_label'] or '(single-arena)'}")
    for arm in s["arms"]:
        print(f"  arm {arm['arm_name']:<16}: {arm['n_candidates']} candidate(s)")
    print(f"  total candidates : {s['total_candidates']}")
    print(f"  frozen_content_hash: {s['frozen_content_hash']}")


def _cli(argv: list[str] | None = None) -> int:
    """Command line: approve, show, or verify."""
    parser = argparse.ArgumentParser(
        prog="polycosci-approve",
        description="Review + sign a pre-MD freeze artifact (no MD, no network).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ap = sub.add_parser("approve", help="review + sign a freeze artifact")
    ap.add_argument("--freeze", required=True, help="path to the freeze JSON artifact")
    ap.add_argument("--approver", required=True, help="approver identity (e.g. your name)")
    ap.add_argument("--note", default=None, help="optional review note")
    ap.add_argument(
        "--expected-hash",
        default=None,
        help="the hash you recorded before MD; the artifact's hash must equal it (recommended)",
    )
    ap.add_argument("--out", default=None, help="where to write the signed approval JSON")
    ap.add_argument(
        "--yes",
        action="store_true",
        help="actually SIGN (without it, this only previews and writes nothing)",
    )
    ap.add_argument(
        "--reject",
        action="store_true",
        help="record a reviewed-and-REJECTED decision (approved=False)",
    )

    show = sub.add_parser("show", help="print what a freeze artifact would authorize")
    show.add_argument("--freeze", required=True, help="path to the freeze JSON artifact")

    ver = sub.add_parser("verify", help="check an approval is bound to a freeze")
    ver.add_argument("--approval", required=True, help="path to the approval JSON")
    ver.add_argument("--freeze", required=True, help="path to the freeze JSON artifact")

    args = parser.parse_args(argv)

    if args.command == "show":
        try:
            artifact = load_freeze_artifact(args.freeze)
            verify_freeze_artifact(artifact)
        except FreezeVerificationError as exc:
            print(
                f"⚠ this freeze does NOT verify (tampered / stale seal): {exc}",
                file=sys.stderr,
            )
            return 1
        except (OSError, ValueError) as exc:
            print(f"cannot read freeze artifact: {exc}", file=sys.stderr)
            return 1
        _print_summary(artifact)
        return 0

    if args.command == "verify":
        try:
            approval = load_approval(args.approval)
            artifact = load_freeze_artifact(args.freeze)
            # Check the seal first
            verify_freeze_artifact(artifact)
        except FreezeVerificationError as exc:
            print(
                f"MISMATCH — the freeze does not verify (tampered / stale seal): {exc}",
                file=sys.stderr,
            )
            return 1
        except (OSError, ValueError) as exc:
            print(f"cannot read inputs: {exc}", file=sys.stderr)
            return 1
        bound = approval.frozen_content_hash == artifact.frozen_content_hash
        if bound and approval.approved:
            print(f"OK: approval by {approval.approver!r} binds this freeze (APPROVED)")
            return 0
        if bound and not approval.approved:
            print("MISMATCH: this approval records a REJECTION (approved=False)")
            return 1
        print(
            "MISMATCH: approval is bound to "
            f"{approval.frozen_content_hash!r}, not this freeze "
            f"{artifact.frozen_content_hash!r}",
            file=sys.stderr,
        )
        return 1

    # command == "approve"
    try:
        artifact = load_freeze_artifact(args.freeze)
        verify_freeze_artifact(artifact, expected_hash=args.expected_hash)
    except FreezeVerificationError as exc:
        print(f"REFUSED — freeze does not verify: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"cannot read freeze artifact: {exc}", file=sys.stderr)
        return 1

    decision = "REJECT" if args.reject else "APPROVE"
    print(f"About to {decision} (approver={args.approver!r}):")
    _print_summary(artifact)
    print(
        "  ⚠ Signing here AUTHORIZES a REAL MD submission for THIS exact frozen "
        "set (a real job on the cluster). It binds your approval to the hash above."
    )
    if not args.yes:
        print("  preview only — nothing signed. Re-run with --yes to actually sign.")
        return 0

    record, _ = approve_freeze_artifact(
        artifact,
        approver=args.approver,
        note=args.note,
        approved=not args.reject,
    )
    out = Path(args.out) if args.out else Path(f"{args.freeze}.approval.json")
    persist_approval(record, out)
    print(f"  signed ({'APPROVED' if record.approved else 'REJECTED'}) -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
