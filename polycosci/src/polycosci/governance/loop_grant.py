"""``LoopGrant``: the signed permission to run a campaign.

It fixes the objective, the library, and the largest number of MD jobs and rounds. Commands:
``python -m polycosci.governance.loop_grant keygen|sign|show|verify``.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field, StrictBool

from .contracts import ClaimLadder, ClaimSpec
from .ledger import canonical_hash, claim_spec_canonical_hash, ladder_canonical_hash

__all__ = [
    "LoopGrant",
    "LoopGrantVerificationError",
    "assert_loop_grant_active",
    "assert_loop_grant_signed",
    "eligible_set_hash",
    "generate_grant_keypair",
    "issue_loop_grant",
    "sign_loop_grant",
    "verify_loop_grant",
    "verify_loop_grant_signature",
    "loop_grant_summary",
    "persist_loop_grant",
    "load_loop_grant",
]

# sha256 hash
_STRICT_SHA256 = re.compile(r"[0-9a-f]{64}")


class LoopGrantVerificationError(Exception):
    """The grant is not valid."""


def eligible_set_hash(candidate_hashes: Iterable[str]) -> str:
    """Hash of a set of candidate hashes; the order does not matter."""
    return canonical_hash(sorted({str(h) for h in candidate_hashes}))


def _grant_seal_payload(
    *,
    approved: bool,
    approver: str,
    claim_spec_hash: str,
    eligibility_report_hash: str,
    eligible_candidate_set_hash: str,
    budget_cap: int,
    max_rounds: int,
    no_progress_patience: int | None,
    arena_label: str,
    nonce: str,
    valid_until: str | None = None,
    claim_ladder_hash: str | None = None,
) -> dict:
    """The fields that the hash of a grant covers."""
    payload = {
        "kind": "loop_grant",
        "approved": bool(approved),
        "approver": approver,
        "claim_spec_hash": claim_spec_hash,
        "eligibility_report_hash": eligibility_report_hash,
        "eligible_candidate_set_hash": eligible_candidate_set_hash,
        "budget_cap": int(budget_cap),
        "max_rounds": int(max_rounds),
        "no_progress_patience": no_progress_patience,
        "arena_label": arena_label,
        "nonce": nonce,
    }
    if valid_until is not None:
        payload["valid_until"] = valid_until
    if claim_ladder_hash is not None:
        payload["claim_ladder_hash"] = claim_ladder_hash
    return payload


class LoopGrant(BaseModel):
    """The signed permission for one campaign."""

    approved: StrictBool = Field(
        description="True iff the signer explicitly approved this grant (STRICT bool — a "
        "truthy string/int can never validate into an approved grant)"
    )
    approver: str = Field(description="Who signed the grant (provenance identity)")
    claim_spec_hash: str = Field(
        description="canonical_hash of the ClaimSpec being searched; for a ladder grant "
        "this is RUNG 0's hash (the starting objective), with the full escalation path "
        "sealed in claim_ladder_hash"
    )
    claim_ladder_hash: str | None = Field(
        default=None,
        description="ladder_canonical_hash of the SEALED ClaimLadder — the ordered rungs + "
        "pre-declared rule that the grant allows. None on a single-objective grant; "
        "folded into the seal ONLY when present.",
    )
    eligibility_report_hash: str = Field(
        description="The candidate_eligibility report hash (the admissible-universe manifest)"
    )
    eligible_candidate_set_hash: str = Field(
        description="eligible_set_hash() of the exact eligible candidate-hash set the loop may submit"
    )
    budget_cap: int = Field(description="Max real MD jobs the loop may submit (the hard ceiling N)")
    max_rounds: int = Field(description="Max loop rounds R")
    no_progress_patience: int | None = Field(
        default=None, description="Stop after K consecutive zero-new-hit rounds (None disables)"
    )
    arena_label: str = Field(description="The single arena label the loop runs under")
    nonce: str = Field(description="Per-run uniqueness (so two grants over the same policy differ)")
    valid_until: str | None = Field(
        default=None,
        description="SEALED ISO-8601 expiry — the authorization lapses after this instant; "
        "real/raw server builds refuse an expired (or expiry-less) grant.",
    )
    grant_content_hash: str = Field(description="Tamper-evident seal over the fields above")
    signature: str | None = Field(
        default=None,
        description="base64 ed25519 signature over grant_content_hash, made with the signer's "
        "private key. It catches accidental edits and anyone who changes a field without that "
        "key. It does not stop a person who controls the account that runs the server, because "
        "that person can replace the grant, the public key, and the expected hash. None on an "
        "unsigned grant (real/raw builds refuse it).",
    )
    note: str | None = Field(default=None, description="Optional free-text note (informational)")
    timestamp: str | None = Field(default=None, description="Optional ISO-8601 timestamp (informational)")


def issue_loop_grant(
    *,
    claim_spec: ClaimSpec | None = None,
    claim_ladder: ClaimLadder | None = None,
    eligibility_report_hash: str,
    eligible_candidate_hashes: Iterable[str] | None = None,
    eligible_candidate_set_hash: str | None = None,
    budget_cap: int,
    max_rounds: int,
    arena_label: str,
    approver: str,
    nonce: str,
    no_progress_patience: int | None = None,
    approved: bool = True,
    note: str | None = None,
    timestamp: str | None = None,
    valid_until: str | None = None,
) -> LoopGrant:
    """Create a grant and compute its hash."""
    if (claim_spec is None) == (claim_ladder is None):
        raise ValueError(
            "provide EXACTLY ONE of claim_spec (a single fixed objective) or "
            "claim_ladder (a sealed escalation ladder), not both or neither"
        )
    if claim_ladder is not None and type(claim_ladder) is not ClaimLadder:
        raise ValueError(
            f"claim_ladder must be an exact ClaimLadder, got {type(claim_ladder).__name__}"
        )
    for _name, _val in (("budget_cap", budget_cap), ("max_rounds", max_rounds)):
        if isinstance(_val, bool) or not isinstance(_val, int) or _val < 0:
            raise ValueError(f"{_name} must be a non-bool int >= 0, got {_val!r}")
    if no_progress_patience is not None and (
        isinstance(no_progress_patience, bool) or not isinstance(no_progress_patience, int)
        or no_progress_patience < 1
    ):
        raise ValueError(
            f"no_progress_patience must be None or a non-bool int >= 1, got {no_progress_patience!r}"
        )
    if (eligible_candidate_hashes is None) == (eligible_candidate_set_hash is None):
        raise ValueError(
            "provide EXACTLY ONE of eligible_candidate_hashes (the full list) or "
            "eligible_candidate_set_hash (a precomputed 64-hex sha256), not both or neither"
        )
    if claim_ladder is not None:
        claim_spec_hash = claim_spec_canonical_hash(claim_ladder.rungs[0])
        claim_ladder_hash: str | None = ladder_canonical_hash(claim_ladder)
    else:
        claim_spec_hash = claim_spec_canonical_hash(claim_spec)
        claim_ladder_hash = None
    if eligible_candidate_set_hash is not None:
        if not (
            isinstance(eligible_candidate_set_hash, str)
            and _STRICT_SHA256.fullmatch(eligible_candidate_set_hash)
        ):
            raise ValueError(
                "eligible_candidate_set_hash must be a strict 64-hex sha256 "
                f"(got {eligible_candidate_set_hash!r})"
            )
        set_hash = eligible_candidate_set_hash
    else:
        set_hash = eligible_set_hash(eligible_candidate_hashes)
    grant_content_hash = canonical_hash(
        _grant_seal_payload(
            approved=approved,
            approver=approver,
            claim_spec_hash=claim_spec_hash,
            eligibility_report_hash=eligibility_report_hash,
            eligible_candidate_set_hash=set_hash,
            budget_cap=budget_cap,
            max_rounds=max_rounds,
            no_progress_patience=no_progress_patience,
            arena_label=arena_label,
            nonce=nonce,
            valid_until=valid_until,
            claim_ladder_hash=claim_ladder_hash,
        )
    )
    return LoopGrant(
        approved=approved,
        approver=approver,
        claim_spec_hash=claim_spec_hash,
        claim_ladder_hash=claim_ladder_hash,
        eligibility_report_hash=eligibility_report_hash,
        eligible_candidate_set_hash=set_hash,
        budget_cap=budget_cap,
        max_rounds=max_rounds,
        no_progress_patience=no_progress_patience,
        arena_label=arena_label,
        nonce=nonce,
        valid_until=valid_until,
        grant_content_hash=grant_content_hash,
        note=note,
        timestamp=timestamp,
    )


def verify_loop_grant(grant: LoopGrant, *, expected_hash: str | None = None) -> bool:
    """Compute the hash again and raise an error if it differs."""
    recomputed = canonical_hash(
        _grant_seal_payload(
            approved=grant.approved,
            approver=grant.approver,
            claim_spec_hash=grant.claim_spec_hash,
            eligibility_report_hash=grant.eligibility_report_hash,
            eligible_candidate_set_hash=grant.eligible_candidate_set_hash,
            budget_cap=grant.budget_cap,
            max_rounds=grant.max_rounds,
            no_progress_patience=grant.no_progress_patience,
            arena_label=grant.arena_label,
            nonce=grant.nonce,
            valid_until=grant.valid_until,
            claim_ladder_hash=grant.claim_ladder_hash,
        )
    )
    if recomputed != grant.grant_content_hash:
        raise LoopGrantVerificationError(
            "loop grant seal MISMATCH: a sealed field was edited after signing "
            "(stored grant_content_hash is stale) — refusing"
        )
    if expected_hash is not None and grant.grant_content_hash != expected_hash:
        raise LoopGrantVerificationError(
            "loop grant hash mismatch: recorded grant_content_hash "
            f"{grant.grant_content_hash!r} != expected {expected_hash!r}"
        )
    return True


def _parse_grant_instant(value: str, *, what: str) -> "datetime":
    """Read an ISO-8601 time; without a time zone it counts as UTC."""
    from datetime import datetime, timezone

    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise LoopGrantVerificationError(
            f"loop grant {what} {value!r} is not a parseable ISO-8601 instant"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def assert_loop_grant_active(
    grant: LoopGrant, *, now_iso: str, require_expiry: bool = True
) -> None:
    """Raise an error if the grant has expired or, by default, has no expiry date."""
    if grant.valid_until is None:
        if require_expiry:
            raise LoopGrantVerificationError(
                "loop grant has no sealed valid_until expiry — refusing a standing "
                "authorization with no lapse. Re-sign the grant request (loop_grant "
                "sign --valid-days N) to issue an expiring grant."
            )
        return
    expiry = _parse_grant_instant(grant.valid_until, what="valid_until")
    now = _parse_grant_instant(now_iso, what="now_iso")
    if now > expiry:
        raise LoopGrantVerificationError(
            f"loop grant EXPIRED: valid_until={grant.valid_until} is in the past "
            f"(now={now_iso}). Re-sign a fresh grant to authorize further work."
        )


# ---------------------------------------------------------------------
# Signature
# ---------------------------------------------------------------------


def _grant_signing_message(grant: LoopGrant) -> bytes:
    """The bytes that are signed."""
    recomputed = canonical_hash(
        _grant_seal_payload(
            approved=grant.approved,
            approver=grant.approver,
            claim_spec_hash=grant.claim_spec_hash,
            eligibility_report_hash=grant.eligibility_report_hash,
            eligible_candidate_set_hash=grant.eligible_candidate_set_hash,
            budget_cap=grant.budget_cap,
            max_rounds=grant.max_rounds,
            no_progress_patience=grant.no_progress_patience,
            arena_label=grant.arena_label,
            nonce=grant.nonce,
            valid_until=grant.valid_until,
            claim_ladder_hash=grant.claim_ladder_hash,
        )
    )
    return recomputed.encode("utf-8")


def _load_ed25519():
    """Import the ed25519 functions."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except Exception as exc:  # noqa: BLE001
        raise LoopGrantVerificationError(
            "ed25519 grant signatures require the 'cryptography' package, which is not "
            "importable in this environment — cannot sign/verify. Install it or run a "
            "content-only (unsigned) grant in non-real modes."
        ) from exc
    return serialization, Ed25519PrivateKey, Ed25519PublicKey, InvalidSignature


def generate_grant_keypair() -> tuple[bytes, bytes]:
    """Create a key pair as ``(private_pem, public_pem)``."""
    serialization, Ed25519PrivateKey, _pub, _inval = _load_ed25519()
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def sign_loop_grant(grant: LoopGrant, *, private_key_pem: bytes) -> LoopGrant:
    """Return the grant with a signature."""
    serialization, _priv_t, _pub_t, _inval = _load_ed25519()
    try:
        private_key = serialization.load_pem_private_key(private_key_pem, password=None)
    except Exception as exc:  # noqa: BLE001
        raise LoopGrantVerificationError(
            f"could not load ed25519 private key: {type(exc).__name__}: {exc}"
        ) from exc
    sig = private_key.sign(_grant_signing_message(grant))
    return grant.model_copy(update={"signature": base64.b64encode(sig).decode("ascii")})


def verify_loop_grant_signature(grant: LoopGrant, *, public_key_pem: bytes) -> bool:
    """Check the signature with the public key."""
    serialization, _priv_t, _pub_t, InvalidSignature = _load_ed25519()
    if not grant.signature:
        raise LoopGrantVerificationError(
            "loop grant has no signature — refusing (an unsigned grant cannot be "
            "verified against the public key; re-sign with loop_grant sign --key)."
        )
    try:
        public_key = serialization.load_pem_public_key(public_key_pem)
    except Exception as exc:  # noqa: BLE001
        raise LoopGrantVerificationError(
            f"could not load ed25519 public key: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        sig = base64.b64decode(grant.signature, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise LoopGrantVerificationError(
            f"loop grant signature is not valid base64: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        public_key.verify(sig, _grant_signing_message(grant))
    except InvalidSignature as exc:
        raise LoopGrantVerificationError(
            "loop grant signature MISMATCH: the signature does not verify against the "
            "provided public key — a sealed field was edited after signing, the wrong "
            "key was used, or the grant was forged (no private key to re-sign)."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise LoopGrantVerificationError(
            "loop grant signature could not be verified — is $POLYCOSCI_GRANT_PUBKEY an ed25519 "
            f"public key? ({type(exc).__name__}: {exc})"
        ) from exc
    return True


def assert_loop_grant_signed(
    grant: LoopGrant, *, public_key_pem: bytes, require_signature: bool = True
) -> None:
    """Raise an error if the signature is missing or wrong; ``require_signature=False`` accepts a
    missing one.
    """
    if not grant.signature:
        if require_signature:
            raise LoopGrantVerificationError(
                "loop grant has no ed25519 signature — refusing a content-only grant in a "
                "mode that requires cryptographic authorization. Re-sign with "
                "loop_grant sign --key <private_key.pem>."
            )
        return
    verify_loop_grant_signature(grant, public_key_pem=public_key_pem)


def loop_grant_summary(grant: LoopGrant) -> dict[str, Any]:
    """The fields that are shown for review."""
    return {
        "approver": grant.approver,
        "approved": grant.approved,
        "claim_spec_hash": grant.claim_spec_hash,
        "claim_ladder_hash": grant.claim_ladder_hash,
        "eligibility_report_hash": grant.eligibility_report_hash,
        "eligible_candidate_set_hash": grant.eligible_candidate_set_hash,
        "budget_cap": grant.budget_cap,
        "max_rounds": grant.max_rounds,
        "no_progress_patience": grant.no_progress_patience,
        "arena_label": grant.arena_label,
        "grant_content_hash": grant.grant_content_hash,
    }


def persist_loop_grant(grant: LoopGrant, path: str | Path) -> Path:
    """Save the grant as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(grant.model_dump(), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return out


def load_loop_grant(path: str | Path) -> LoopGrant:
    """Load a grant from JSON without checking it."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return LoopGrant.model_validate(data)


def grant_from_request(request: dict) -> LoopGrant:
    """Create a grant from a request."""
    if "claim_spec" in request and "claim_ladder" in request:
        raise ValueError(
            "grant request must carry EXACTLY ONE of 'claim_spec' or 'claim_ladder' — "
            "both is ambiguous about which objective is approved."
        )
    claim_ladder = (
        ClaimLadder.model_validate(request["claim_ladder"])
        if "claim_ladder" in request
        else None
    )
    claim_spec = (
        ClaimSpec.model_validate(request["claim_spec"]) if claim_ladder is None else None
    )
    approved = _require_exact_bool_approved(request)
    return issue_loop_grant(
        claim_spec=claim_spec,
        claim_ladder=claim_ladder,
        eligibility_report_hash=request["eligibility_report_hash"],
        # The full list of candidates or its hash
        eligible_candidate_hashes=request.get("eligible_candidate_hashes"),
        eligible_candidate_set_hash=request.get("eligible_candidate_set_hash"),
        budget_cap=request["budget_cap"],
        max_rounds=request["max_rounds"],
        no_progress_patience=request.get("no_progress_patience"),
        arena_label=request["arena_label"],
        approver=request["approver"],
        nonce=request["nonce"],
        approved=approved,
        note=request.get("note"),
        timestamp=request.get("timestamp"),
        valid_until=request.get("valid_until"),
    )


def _require_exact_bool_approved(request: dict) -> bool:
    """The approval in the request: a real boolean, False when missing."""
    if "approved" not in request:
        return False
    value = request["approved"]
    if not isinstance(value, bool):
        raise ValueError(
            "grant request 'approved' must be an EXACT bool (true/false), got "
            f"{type(value).__name__} {value!r}; refusing to coerce (a truthy string like "
            "'false' must NOT authorize a loop)."
        )
    return value


def _cli(argv: list[str] | None = None) -> int:  # pragma: no cover
    """Command line: create keys, and sign, show, or verify a grant."""
    parser = argparse.ArgumentParser(prog="loop_grant", description="Sign/inspect a LoopGrant.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    keygen = sub.add_parser(
        "keygen", help="generate an ed25519 keypair for grant signing (do this ONCE)"
    )
    keygen.add_argument(
        "--private-out", required=True, help="path to write the PRIVATE key PEM "
        "(keep it secret, best under another account than the server's)"
    )
    keygen.add_argument(
        "--public-out", required=True, help="path to write the PUBLIC key PEM (commit this)"
    )

    sign = sub.add_parser("sign", help="review + sign a loop-grant REQUEST (two-step)")
    sign.add_argument("--request", required=True, help="path to a grant-request JSON")
    sign.add_argument("--out", default=None, help="where to write the signed grant JSON")
    sign.add_argument("--yes", action="store_true", help="actually sign (else preview only)")
    sign.add_argument(
        "--valid-days",
        type=int,
        default=30,
        help="expiry to SEAL into the grant when the request carries no valid_until "
        "(days from now; real/raw servers refuse an expiry-less grant)",
    )
    sign.add_argument(
        "--key",
        default=None,
        help="path to the ed25519 PRIVATE key PEM (loop_grant keygen). REQUIRED to sign for "
        "real/raw use — without it the grant is content-sealed only and real/raw servers refuse it.",
    )
    sign.add_argument(
        "--ledger",
        default=None,
        help="ledger of signed grants to append this signing to (hash-chained JSONL, e.g. "
        "GRANTS_LEDGER.jsonl). Servers launched with "
        "$POLYCOSCI_GRANT_LEDGER refuse grants absent from it.",
    )

    show = sub.add_parser("show", help="print + re-verify a signed grant")
    show.add_argument("--grant", required=True)

    ver = sub.add_parser("verify", help="re-verify a grant's seal (+ optional expected hash)")
    ver.add_argument("--grant", required=True)
    ver.add_argument("--expected-hash", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "keygen":
        try:
            private_pem, public_pem = generate_grant_keypair()
            # Only the owner can read the file
            fd = os.open(args.private_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(private_pem)
            os.chmod(args.private_out, 0o600)
            Path(args.public_out).write_bytes(public_pem)
        except (LoopGrantVerificationError, OSError) as exc:
            print(f"keygen failed: {exc}", file=sys.stderr)
            return 2
        print(f"  private key -> {args.private_out}  (keep it secret; never commit it)")
        print(f"  public  key -> {args.public_out}  (commit this; export POLYCOSCI_GRANT_PUBKEY)")
        return 0

    if args.cmd in ("show", "verify"):
        try:
            grant = load_loop_grant(args.grant)
            verify_loop_grant(
                grant, expected_hash=getattr(args, "expected_hash", None)
            )
        except (LoopGrantVerificationError, OSError, ValueError) as exc:
            print(f"REFUSED — grant does not verify: {exc}", file=sys.stderr)
            return 1
        if args.cmd == "verify":
            print(
                f"OK: grant seal verifies (approved={grant.approved}, "
                f"approver={grant.approver!r})"
            )
            return 0
        for key, val in loop_grant_summary(grant).items():
            print(f"  {key:<28}: {val}")
        return 0

    # sign
    try:
        request = json.loads(Path(args.request).read_text(encoding="utf-8"))
        if not request.get("valid_until"):
            # Default expiry date
            from datetime import datetime, timedelta, timezone

            request["valid_until"] = (
                datetime.now(timezone.utc) + timedelta(days=max(1, args.valid_days))
            ).isoformat(timespec="seconds")
        grant = grant_from_request(request)
    except (OSError, KeyError, ValueError) as exc:
        print(f"cannot build grant from request: {exc}", file=sys.stderr)
        return 2
    print(f"About to SIGN a loop grant (approver={grant.approver!r}, approved={grant.approved}):")
    for key, val in loop_grant_summary(grant).items():
        print(f"  {key:<28}: {val}")
    if not args.key:
        print(
            "  NOTE: no --key given — the grant will be CONTENT-SEALED ONLY (no ed25519 "
            "signature). real/raw servers REFUSE an unsigned grant; pass --key <private.pem> "
            "(loop_grant keygen) to authorize a real run.",
            file=sys.stderr,
        )
    if not args.yes:
        print("  preview only — nothing signed. Re-run with --yes to sign.")
        return 0
    # Sign with the private key
    if args.key:
        try:
            grant = sign_loop_grant(grant, private_key_pem=Path(args.key).read_bytes())
        except (LoopGrantVerificationError, OSError) as exc:
            print(f"cannot sign grant: {exc}", file=sys.stderr)
            return 2
    out = args.out or f"loop_grant_{grant.grant_content_hash[:12]}.json"
    persist_loop_grant(grant, out)
    print(f"  signed -> {out}")
    print(f"  grant_content_hash (record as $POLYCOSCI_GRANT_HASH): {grant.grant_content_hash}")
    if args.ledger:
        from datetime import datetime, timezone

        from .grant_ledger import append_grant_entry

        entry = append_grant_entry(
            args.ledger,
            grant=grant,
            signed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        print(
            f"  added to the ledger of signed grants {args.ledger} "
            f"(entry_hash {entry['entry_hash'][:12]}…; commit this file)"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
