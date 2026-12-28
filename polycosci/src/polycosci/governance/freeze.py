"""Seal a set of candidates before MD, and check the seal later.

Commands: ``python -m polycosci.governance.freeze create|verify``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .contracts import ClaimSpec, SearchProgramCard
from .ledger import canonical_hash, claim_spec_canonical_hash, freeze_arm

from .contracts import CandidateRecord


class FreezeVerificationError(Exception):
    """The freeze is not valid."""


@dataclass(frozen=True)
class ArmFreezeInput:
    """Input for sealing one arm."""

    arm_name: str
    card: SearchProgramCard | None
    candidate_hashes: list[str] = field(default_factory=list)


class FrozenArmEntry(BaseModel):
    """The sealed candidates of one arm."""

    arm_name: str
    program_hash: str | None = Field(
        default=None,
        description=(
            "canonical_hash of the SearchProgramCard.model_dump() for the "
            "strategist arm; null for a baseline arm with no LLM card"
        ),
    )
    candidate_hashes: list[str] = Field(
        default_factory=list,
        description="SORTED candidate_hash values frozen for this arm",
    )


class FreezeArtifact(BaseModel):
    """All sealed arms with one common hash."""

    artifact_kind: str = Field(
        default="pre_md_freeze",
        description="Self-describing tag: this is a PRE-MD freeze (no κ inside)",
    )
    claim_spec: dict = Field(
        description="ClaimSpec.model_dump() — the frozen objective + windows",
    )
    claim_spec_hash: str = Field(
        description="canonical_hash of claim_spec",
    )
    prereg_path: str = Field(
        description="Path of the pre-registration document that was hashed",
    )
    prereg_sha256: str = Field(
        description="sha256 hex digest of the pre-registration document bytes",
    )
    arena_label: str = Field(
        default="",
        description=(
            "Arena this freeze is for (e.g. 'arena_a'); folded into the seal ONLY "
            "when set, so a per-arena freeze binds its arena and two arenas that "
            "promote identical sets still seal differently. '' for a single-arena "
            "freeze (backward-compatible)."
        ),
    )
    arms: list[FrozenArmEntry] = Field(
        default_factory=list,
        description="Per-arm frozen commitments, SORTED by arm_name",
    )
    frozen_content_hash: str = Field(
        description=(
            "canonical_hash over {artifact_kind, claim_spec_hash, "
            "prereg_sha256, arms (as sorted dicts)}; the tamper-evident seal"
        ),
    )


def _sha256_file(path: Path) -> str:
    """sha256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seal_payload(
    *,
    artifact_kind: str,
    claim_spec_hash: str,
    prereg_path: str,
    prereg_sha256: str,
    arms: list[FrozenArmEntry],
    arena_label: str = "",
) -> dict:
    """The values that the hash covers."""
    payload: dict = {
        "artifact_kind": artifact_kind,
        "claim_spec_hash": claim_spec_hash,
        "prereg_path": prereg_path,
        "prereg_sha256": prereg_sha256,
        "arms": [
            {
                "arm_name": entry.arm_name,
                "program_hash": entry.program_hash,
                "candidate_hashes": list(entry.candidate_hashes),
            }
            for entry in sorted(arms, key=lambda e: e.arm_name)
        ],
    }
    if arena_label:
        payload["arena_label"] = arena_label
    return payload


def _arm_entry(arm: ArmFreezeInput) -> FrozenArmEntry:
    """Build the sealed entry of one arm."""
    if arm.card is not None:
        program_hash: str | None = freeze_arm(
            arm_name=arm.arm_name,
            search_program_card=arm.card,
            candidate_records=[],
            llm_model=arm.card.provenance.llm_model,
            prompt_hash=arm.card.provenance.prompt_hash,
        ).program_hash
    else:
        program_hash = None
    return FrozenArmEntry(
        arm_name=arm.arm_name,
        program_hash=program_hash,
        candidate_hashes=sorted(arm.candidate_hashes),
    )


def build_freeze_artifact(
    *,
    claim_spec: ClaimSpec,
    prereg_path: str | Path,
    arms: list[ArmFreezeInput],
    arena_label: str = "",
) -> FreezeArtifact:
    """Build the freeze."""
    prereg = Path(prereg_path)
    prereg_sha256 = _sha256_file(prereg)

    claim_spec_dump = claim_spec.model_dump()
    claim_spec_hash = claim_spec_canonical_hash(claim_spec)

    arm_entries = [_arm_entry(arm) for arm in arms]
    arm_entries.sort(key=lambda e: e.arm_name)

    artifact_kind = "pre_md_freeze"
    frozen_content_hash = canonical_hash(
        _seal_payload(
            artifact_kind=artifact_kind,
            claim_spec_hash=claim_spec_hash,
            prereg_path=str(prereg),
            prereg_sha256=prereg_sha256,
            arms=arm_entries,
            arena_label=arena_label,
        )
    )

    return FreezeArtifact(
        artifact_kind=artifact_kind,
        claim_spec=claim_spec_dump,
        claim_spec_hash=claim_spec_hash,
        prereg_path=str(prereg),
        prereg_sha256=prereg_sha256,
        arena_label=arena_label,
        arms=arm_entries,
        frozen_content_hash=frozen_content_hash,
    )


def persist_freeze_artifact(
    artifact: FreezeArtifact, path: str | Path
) -> Path:
    """Save the freeze as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        artifact.model_dump(), sort_keys=True, separators=(",", ":")
    )
    out.write_text(text, encoding="utf-8")
    return out


def load_freeze_artifact(path: str | Path) -> FreezeArtifact:
    """Load a freeze from JSON."""
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return FreezeArtifact.model_validate(data)


def _recompute_seal_hash(artifact: FreezeArtifact) -> str:
    """Compute the hash of a freeze again."""
    recomputed_claim_hash = claim_spec_canonical_hash(artifact.claim_spec)
    return canonical_hash(
        _seal_payload(
            artifact_kind=artifact.artifact_kind,
            claim_spec_hash=recomputed_claim_hash,
            prereg_path=artifact.prereg_path,
            prereg_sha256=artifact.prereg_sha256,
            arms=artifact.arms,
            arena_label=artifact.arena_label,
        )
    )


def verify_freeze_artifact(
    artifact_or_path: FreezeArtifact | str | Path,
    *,
    expected_hash: str | None = None,
    prereg_path: str | Path | None = None,
) -> bool:
    """Check a freeze and raise an error if anything differs."""
    if isinstance(artifact_or_path, FreezeArtifact):
        artifact = artifact_or_path
    else:
        artifact = load_freeze_artifact(artifact_or_path)

    # 0. Compare with the expected hash
    if expected_hash is not None and artifact.frozen_content_hash != expected_hash:
        raise FreezeVerificationError(
            "expected hash mismatch: artifact frozen_content_hash "
            f"{artifact.frozen_content_hash!r} != the hash recorded before MD "
            f"{expected_hash!r} — the freeze artifact was replaced after that "
            "hash was recorded"
        )

    # 1. The objective must match its hash
    recomputed_claim_hash = claim_spec_canonical_hash(artifact.claim_spec)
    if recomputed_claim_hash != artifact.claim_spec_hash:
        raise FreezeVerificationError(
            "claim_spec_hash mismatch: recorded "
            f"{artifact.claim_spec_hash!r} != recomputed "
            f"{recomputed_claim_hash!r} (the ClaimSpec body was altered)"
        )

    # 2. The seal must match its content
    recomputed = _recompute_seal_hash(artifact)
    if recomputed != artifact.frozen_content_hash:
        raise FreezeVerificationError(
            "frozen_content_hash mismatch: recorded "
            f"{artifact.frozen_content_hash!r} != recomputed {recomputed!r} "
            "(the freeze artifact was tampered with after it was sealed)"
        )

    # 3. The pre-registration file must be unchanged
    if prereg_path is not None:
        live_sha = _sha256_file(Path(prereg_path))
        if live_sha != artifact.prereg_sha256:
            raise FreezeVerificationError(
                "prereg sha256 mismatch: live file "
                f"{str(prereg_path)!r} hashes to {live_sha!r} but the artifact "
                f"recorded {artifact.prereg_sha256!r} — the pre-registration "
                "document was swapped after the freeze"
            )

    return True


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


class FreezeCreateError(Exception):
    """The freeze cannot be created."""


def _load_candidates_for_create(args: argparse.Namespace) -> list[CandidateRecord]:
    """Load the candidates from the one given source."""
    chosen = [
        name
        for name, val in (
            ("--candidates", args.candidates),
            ("--smiles", args.smiles),
            ("--smiles-file", args.smiles_file),
        )
        if val
    ]
    if len(chosen) != 1:
        raise FreezeCreateError(
            "exactly ONE candidate source is required: --candidates OR --smiles "
            f"OR --smiles-file (got {len(chosen)}: {chosen or 'none'})"
        )

    if args.candidates:
        # A JSON list of candidates
        from .pilot import load_candidate_pool

        return load_candidate_pool(args.candidates)

    # SMILES from the command line or a file
    if args.smiles:
        raw = [(i + 1, s.strip()) for i, s in enumerate(args.smiles.split(","))]
    else:  # args.smiles_file
        lines = Path(args.smiles_file).read_text(encoding="utf-8").splitlines()
        raw = [(i + 1, s.strip()) for i, s in enumerate(lines)]
    # Ignore empty lines at the end
    while raw and not raw[-1][1]:
        raw.pop()
    for idx, s in raw:
        if not s:
            raise FreezeCreateError(
                f"empty SMILES at row {idx}: refusing to silently drop a blank row "
                f"and freeze a partial set — remove the blank row or fix the input"
            )
    rows = raw
    if not rows:
        raise FreezeCreateError(
            "no SMILES found in the supplied --smiles / --smiles-file input"
        )

    from .adapters_local import build_candidate

    pool: list[CandidateRecord] = []
    for idx, smiles in rows:
        try:
            pool.append(build_candidate(smiles, source=args.source))
        except (ValueError, TypeError) as exc:
            # Report the wrong SMILES and its row
            raise FreezeCreateError(
                f"unparseable SMILES at row {idx}: {smiles!r} — {exc}"
            ) from exc
    return pool


def _persist_candidate_pool(pool: list[CandidateRecord], path: str | Path) -> Path:
    """Save the candidates as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([c.model_dump() for c in pool], indent=2),
        encoding="utf-8",
    )
    return out


def _load_claim_spec_for_create(path: str | Path) -> ClaimSpec:
    """Load the objective from JSON."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise FreezeCreateError(f"cannot read --claim-spec {str(path)!r}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise FreezeCreateError(f"--claim-spec is not valid JSON: {exc}") from exc
    try:
        return ClaimSpec.model_validate(data)
    except Exception as exc:  # noqa: BLE001
        raise FreezeCreateError(
            f"--claim-spec is not a valid ClaimSpec: {exc}"
        ) from exc


def _run_create(args: argparse.Namespace) -> int:
    """Create a freeze from the command-line options."""
    from .pilot import PilotError

    try:
        claim_spec = _load_claim_spec_for_create(args.claim_spec)
        pool = _load_candidates_for_create(args)
    except (FreezeCreateError, PilotError, OSError, ValueError) as exc:
        print(f"FREEZE CREATE FAILED: {exc}", file=sys.stderr)
        return 1

    if not pool:
        print(
            "FREEZE CREATE FAILED: the candidate pool is empty (nothing to freeze)",
            file=sys.stderr,
        )
        return 1

    # The pre-registration file must exist
    if not Path(args.prereg).is_file():
        print(
            f"FREEZE CREATE FAILED: --prereg file not found: {args.prereg!r}",
            file=sys.stderr,
        )
        return 1

    # Write the candidates first and the freeze last
    candidates_written: Path | None = None
    if not args.candidates:
        candidates_out = args.candidates_out or f"{args.out}.candidates.json"
        try:
            candidates_written = _persist_candidate_pool(pool, candidates_out)
        except OSError as exc:
            print(f"FREEZE CREATE FAILED: {exc}", file=sys.stderr)
            return 1

    arm = ArmFreezeInput(
        arm_name=args.arm_name,
        card=None,
        candidate_hashes=[c.candidate_hash for c in pool],
    )
    try:
        artifact = build_freeze_artifact(
            claim_spec=claim_spec,
            prereg_path=args.prereg,
            arms=[arm],
            arena_label=args.arena_label,
        )
        out = persist_freeze_artifact(artifact, args.out)
    except (OSError, ValueError) as exc:
        print(f"FREEZE CREATE FAILED: {exc}", file=sys.stderr)
        return 1

    if candidates_written is not None:
        print(f"wrote candidate pool -> {candidates_written}")
    print("OK: freeze artifact created")
    print(f"  out                : {out}")
    print(f"  frozen_content_hash: {artifact.frozen_content_hash}")
    print(f"  claim_spec_hash    : {artifact.claim_spec_hash}")
    print(f"  candidates         : {len(pool)}")
    print(f"  arena_label        : {artifact.arena_label or '(single-arena)'}")
    return 0


def _cli(argv: list[str] | None = None) -> int:
    """Command line: ``create`` or ``verify`` a freeze."""
    parser = argparse.ArgumentParser(
        prog="polycosci-freeze",
        description=(
            "Create or verify a pre-MD freeze artifact's tamper-evident seal "
            "(no MD, no network)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create_p = sub.add_parser(
        "create",
        help="build a freeze artifact from a candidate pool (drives the pilot)",
    )
    create_p.add_argument(
        "--candidates",
        default=None,
        help="path to a candidates.json (a JSON list of CandidateRecord dumps — "
        "the SAME file the pilot consumes)",
    )
    create_p.add_argument(
        "--smiles",
        default=None,
        help="comma-separated SMILES list; each is RDKit-validated + hashed via "
        "build_candidate (unparseable SMILES fail loud)",
    )
    create_p.add_argument(
        "--smiles-file",
        default=None,
        help="path to a file with one SMILES per line (RDKit-validated + hashed)",
    )
    create_p.add_argument(
        "--source",
        default="PI1M",
        help="candidate source label for the SMILES forms (default: PI1M)",
    )
    create_p.add_argument(
        "--candidates-out",
        default=None,
        help="where to write the resolved pool for the SMILES forms so the pilot "
        "has its --candidates (default: <out>.candidates.json)",
    )
    create_p.add_argument(
        "--claim-spec",
        required=True,
        help="path to a ClaimSpec JSON (the EXPLICIT objective + windows — no "
        "hidden default threshold)",
    )
    create_p.add_argument(
        "--prereg",
        required=True,
        help="path to the pre-registration document (its sha256 is sealed into "
        "the freeze); must exist",
    )
    create_p.add_argument(
        "--arm-name",
        default="pilot",
        help="name of the single frozen arm (default: pilot)",
    )
    create_p.add_argument(
        "--arena-label",
        default="",
        help="arena label folded into the seal when set (default: '' = single-arena)",
    )
    create_p.add_argument(
        "--out", required=True, help="where to write the freeze JSON artifact"
    )

    verify_p = sub.add_parser(
        "verify", help="verify a persisted freeze artifact"
    )
    verify_p.add_argument(
        "artifact", help="path to the persisted freeze JSON artifact"
    )
    verify_p.add_argument(
        "--prereg",
        default=None,
        help=(
            "optional path to the live pre-registration document to "
            "re-check its sha256 against the recorded one"
        ),
    )
    verify_p.add_argument(
        "--expected-hash",
        default=None,
        help=(
            "the pre-MD frozen_content_hash recorded in an EXTERNAL immutable "
            "store (git commit / ledger). When given, the artifact's recorded "
            "hash must equal it — catches a recomputed-and-resealed forgery the "
            "internal seal check cannot. STRONGLY recommended for a real gate."
        ),
    )
    args = parser.parse_args(argv)

    if args.command == "create":
        return _run_create(args)

    if args.command == "verify":
        try:
            verify_freeze_artifact(
                args.artifact,
                expected_hash=args.expected_hash,
                prereg_path=args.prereg,
            )
        except (FreezeVerificationError, OSError, ValueError) as exc:
            print(f"FREEZE VERIFY FAILED: {exc}", file=sys.stderr)
            return 1
        # Compare with the recorded hash
        if args.expected_hash:
            extra = "expected hash"
            if args.prereg:
                extra += " + live prereg sha256"
            print(
                f"OK: freeze artifact verified ({args.artifact}) — internal seal + {extra}"
            )
        else:
            checked = "internal seal"
            if args.prereg:
                checked += " + live prereg sha256"
            print(
                f"OK: {checked} self-consistent ({args.artifact}) — but NO expected "
                "hash was checked, so this does NOT prove the freeze matches the "
                "pre-MD commitment (a recomputed-and-resealed artifact would also "
                "pass). Pass --expected-hash <recorded frozen_content_hash> to check "
                "that too."
            )
        return 0

    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
