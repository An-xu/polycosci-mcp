"""Start the MCP server over stdio: ``python -m polycosci.governance.mcp_stdio_main``.

``POLYCOSCI_MCP_MODE`` selects the mode: demo (default), search, real, or raw.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

from polycosci.schemas.messages import PropertyType

from .adept_lane_ledger import AdeptLaneLedger
from .adept_primitives import AdeptSubmissionRefused
from .loop_grant import LoopGrantVerificationError
from .mcp_server import GovernanceMCPServer, build_governance_mcp, serve_stdio
from .mcp_audit_session import MCPAuditSession
from .mcp_session_log import JsonlToolCallSink, default_event_log_path

# Polymers of the demo
DEMO_UNIVERSE_SMILES = (
    "*CC(*)",
    "*CC(*)C",
    "*CC(*)Cl",
    "*CC(*)C#N",
    "*OCC(*)",
    "*CC(*)c1ccccc1",
)

# Config file with the cluster settings
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "default.yaml"

# Keys of the ``mcp:`` block in default.yaml and the environment variables they fill
_MCP_CONFIG_TO_ENV: dict[str, str] = {
    "mode": "POLYCOSCI_MCP_MODE",
    "loop_grant": "POLYCOSCI_LOOP_GRANT",
    "claim_spec": "POLYCOSCI_CLAIM_SPEC",
    "claim_ladder": "POLYCOSCI_CLAIM_LADDER",
    "eligible_universe": "POLYCOSCI_ELIGIBLE_UNIVERSE",
    "grant_hash": "POLYCOSCI_GRANT_HASH",
    "grant_pubkey": "POLYCOSCI_GRANT_PUBKEY",
    "grant_ledger": "POLYCOSCI_GRANT_LEDGER",
    "grant_budget": "POLYCOSCI_GRANT_BUDGET",
    "raw_adept_properties": "POLYCOSCI_RAW_ADEPT_PROPERTIES",
    "adept_lane_ledger": "POLYCOSCI_ADEPT_LANE_LEDGER",
    "adept_batch_registry": "POLYCOSCI_ADEPT_BATCH_REGISTRY",
}


def _env_with_mcp_config(env: Mapping[str, str]) -> dict[str, str]:
    """Fill missing environment variables from the ``mcp:`` block of the config file."""
    merged: dict[str, str] = dict(env)
    cfg_path = env.get("POLYCOSCI_CONFIG")
    if not cfg_path:
        return merged
    try:
        import yaml
    except ImportError:
        return merged
    p = Path(cfg_path)
    if not p.exists():
        return merged
    try:
        config = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:
        return merged
    mcp_cfg = config.get("mcp") if isinstance(config, dict) else None
    if not isinstance(mcp_cfg, Mapping):
        return merged
    # An objective or a library from the environment replaces the one in the config
    skip_env_keys: set[str] = set()
    if merged.get("POLYCOSCI_CLAIM_SPEC") or merged.get("POLYCOSCI_CLAIM_LADDER"):
        skip_env_keys |= {"POLYCOSCI_CLAIM_SPEC", "POLYCOSCI_CLAIM_LADDER"}
    if merged.get("POLYCOSCI_UNIVERSE_SOURCE") or merged.get("POLYCOSCI_ELIGIBLE_UNIVERSE"):
        skip_env_keys.add("POLYCOSCI_ELIGIBLE_UNIVERSE")
    for cfg_key, env_key in _MCP_CONFIG_TO_ENV.items():
        if env_key in skip_env_keys:
            continue
        if not merged.get(env_key):
            val = mcp_cfg.get(cfg_key)
            if val is not None and str(val).strip():
                merged[env_key] = str(val).strip()
    return merged


def _adept_executor_from_oracle(oracle: Any) -> Any | None:
    """The ADEPT wrapper inside a real ADEPT oracle, or None."""

    for attr in ("adept_executor", "wrapper", "_wrapper"):
        candidate = getattr(oracle, attr, None)
        if candidate is None:
            continue
        if all(
            callable(getattr(candidate, method, None))
            for method in ("submit", "poll_status", "get_results", "get_error_log")
        ):
            return candidate
    return None


def _adept_submission_ledger_from_oracle(oracle: Any) -> Any | None:
    """The ``SubmissionLedger`` inside a real ADEPT oracle, or None."""

    from .submission_ledger import SubmissionLedger

    for attr in ("submission_ledger", "_submission_ledger"):
        candidate = getattr(oracle, attr, None)
        if type(candidate) is SubmissionLedger:
            return candidate
    return None


def _raw_adept_grant_authorizer(
    *,
    grant: Any,
    expected_grant_hash: str,
    eligible_candidate_hashes: list[str],
    raw_measurement_properties: set[PropertyType] | None,
) -> Callable[[Any, Any], None]:
    """Build the function that checks a raw measurement against the grant."""

    from .loop_grant import (
        assert_loop_grant_active,
        eligible_set_hash,
        verify_loop_grant,
    )

    eligible = frozenset(str(h) for h in eligible_candidate_hashes)
    eligible_hash = eligible_set_hash(eligible)

    allowed = frozenset(raw_measurement_properties or set())

    def _authorize(candidate: Any, properties: Any) -> None:
        verify_loop_grant(grant, expected_hash=expected_grant_hash)
        # The grant must not have expired
        from datetime import datetime, timezone

        try:
            assert_loop_grant_active(
                grant,
                now_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                require_expiry=False,
            )
        except LoopGrantVerificationError as exc:
            raise AdeptSubmissionRefused("grant_expired") from exc
        if grant.approved is not True:
            raise AdeptSubmissionRefused("grant_not_approved")
        if eligible_hash != grant.eligible_candidate_set_hash:
            raise AdeptSubmissionRefused("eligible_set_mismatch")
        if candidate.candidate_hash not in eligible:
            raise AdeptSubmissionRefused("candidate_not_eligible")
        requested = {
            prop.property
            for prop in properties
            if isinstance(getattr(prop, "property", None), PropertyType)
        }
        if not allowed or not requested.issubset(allowed):
            raise AdeptSubmissionRefused("property_outside_measurement_scope")

    return _authorize


def _load_verified_active_grant(env: Mapping[str, str], grant_path: str, *, mode: str):
    """Load the signed grant and check its hash, expiry date, signature, and, if set, its ledger
    entry.
    """
    from datetime import datetime, timezone

    from .loop_grant import (
        assert_loop_grant_active,
        assert_loop_grant_signed,
        load_loop_grant,
        verify_loop_grant,
    )

    anchor = (env.get("POLYCOSCI_GRANT_HASH") or "").strip()
    if not anchor:
        raise RealModeUnavailable(
            f"{mode} mode requires $POLYCOSCI_GRANT_HASH — the hash of the signed "
            "LoopGrant (the grant_content_hash printed at signing time; keep a copy outside "
            "the grant file, for example in your run notes). The hash inside the file alone "
            "cannot prove that the file was not replaced; export the hash and relaunch."
        )
    # Optional: the grant must be in the ledger of signed grants
    ledger_ref = (env.get("POLYCOSCI_GRANT_LEDGER") or "").strip()
    if ledger_ref:
        from .grant_ledger import GrantLedgerError, ledger_contains

        try:
            in_ledger = ledger_contains(ledger_ref, anchor)
        except (GrantLedgerError, OSError) as exc:
            raise RealModeUnavailable(
                f"{mode} mode: $POLYCOSCI_GRANT_LEDGER is set but the ledger of signed "
                f"grants is unusable ({exc}) — the server does not start without it."
            ) from exc
        if not in_ledger:
            raise RealModeUnavailable(
                f"{mode} mode: grant hash {anchor[:12]}… is NOT in the ledger of signed "
                f"grants {ledger_ref} — sign every grant with "
                "`loop_grant sign --ledger`."
            )
    # Public key that checks the signature
    pubkey_ref = (env.get("POLYCOSCI_GRANT_PUBKEY") or "").strip()
    if not pubkey_ref:
        raise RealModeUnavailable(
            f"{mode} mode requires $POLYCOSCI_GRANT_PUBKEY — the signer's ed25519 public "
            "key (a PEM file path, OR the PEM text inline). The grant must carry a valid "
            "signature made with the matching PRIVATE key (keep it secret, best under another "
            "account than the server's); the server verifies with the public key. Generate a "
            "keypair with `loop_grant keygen` and export the public key."
        )
    # Take the key itself or a file path
    if pubkey_ref.startswith("-----BEGIN"):
        public_key_pem = pubkey_ref.encode("utf-8")
    else:
        try:
            public_key_pem = Path(pubkey_ref).read_bytes()
        except OSError as exc:
            raise RealModeUnavailable(
                f"{mode} mode: $POLYCOSCI_GRANT_PUBKEY -> {pubkey_ref} is unreadable "
                f"({type(exc).__name__}) — cannot verify the grant signature."
            ) from exc

    grant = load_loop_grant(grant_path)
    verify_loop_grant(grant, expected_hash=anchor)
    assert_loop_grant_signed(grant, public_key_pem=public_key_pem)
    assert_loop_grant_active(
        grant, now_iso=datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    return grant, anchor


def _parse_raw_adept_properties(value: str | None) -> set[PropertyType] | None:
    """Parse the list of properties that raw mode may measure."""

    if value is None or not value.strip():
        return None
    tokens = [part.strip().lower() for part in value.split(",") if part.strip()]
    if any(token in {"*", "all"} for token in tokens):
        return set(PropertyType)
    out: set[PropertyType] = set()
    for token in tokens:
        try:
            out.add(PropertyType(token))
        except ValueError as exc:
            valid = ", ".join(sorted(p.value for p in PropertyType))
            raise RealModeUnavailable(
                f"unknown POLYCOSCI_RAW_ADEPT_PROPERTIES value {token!r}; "
                f"expected comma-separated values from: {valid}, or 'all'."
            ) from exc
    return out


def _typing_preflight_from_env(env: Mapping[str, str]) -> Any | None:
    """Build the optional atom-typing check from the environment."""

    raw = str(env.get("POLYCOSCI_PYSIMM_TYPING_DRY_RUN_CMD", "")).strip()
    if not raw:
        return None
    try:
        timeout_sec = float(env.get("POLYCOSCI_PYSIMM_TYPING_DRY_RUN_TIMEOUT_SEC", "30"))
    except ValueError as exc:
        raise RealModeUnavailable(
            "POLYCOSCI_PYSIMM_TYPING_DRY_RUN_TIMEOUT_SEC must be a number of seconds"
        ) from exc
    from .adapters_local import PysimmTypingDryRunCommand

    return PysimmTypingDryRunCommand(shlex.split(raw), timeout_sec=timeout_sec)


def _raw_adept_budget_reserver(
    *,
    grant: Any,
    budget_ledger: Any | None,
) -> Callable[[Any, Any], None]:
    """Build the function that takes one job from the grant's budget before a raw submission."""

    from .grant_budget import GrantBudgetLedger

    def _reserve(candidate: Any, _properties: Any, idempotency_key: str) -> None:
        if type(budget_ledger) is not GrantBudgetLedger:
            raise AdeptSubmissionRefused("grant_budget_unavailable")
        if not GrantBudgetLedger.try_reserve(
            budget_ledger,
            grant.grant_content_hash,
            grant.budget_cap,
            candidate_hash=idempotency_key or None,
        ):
            raise AdeptSubmissionRefused("grant_budget_exhausted")

    return _reserve


def _raw_adept_budget_refunder(
    *,
    grant: Any,
    budget_ledger: Any | None,
) -> Callable[[Any, Any], None]:
    """Build the function that gives the job back when a raw submission queued nothing."""

    from .grant_budget import GrantBudgetLedger

    def _refund(candidate: Any, _properties: Any, idempotency_key: str) -> None:
        if type(budget_ledger) is not GrantBudgetLedger:
            return
        if not idempotency_key:
            return
        try:
            GrantBudgetLedger.release(
                budget_ledger, grant.grant_content_hash, idempotency_key
            )
        except Exception:  # noqa: BLE001
            pass

    return _refund


def build_governed_server(
    *,
    oracle: Any,
    universe: list,
    matcher: Any,
    training_set: Any,
    arena_assignment: dict,
    surrogate: Any | None = None,
    typing_preflight: Any | None = None,
    generator: Any | None = None,
    adept_executor: Any | None = None,
    adept_submission_authorizer: Callable[[Any, Any], None] | None = None,
    adept_submission_reserver: Callable[[Any, Any], None] | None = None,
    adept_submission_refunder: Callable[[Any, Any], None] | None = None,
    adept_submission_ledger: Any | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    adept_batch_registry_path: Path | str | None = None,
    claim_spec: Any | None = None,
    # Offer unseal_round; None reads POLYCOSCI_ADAPTIVE_DISCLOSURE
    adaptive_disclosure: bool | None = None,
    claim_ladder: Any | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
    budget_snapshot: Callable[[], tuple[int, int]] | None = None,
) -> GovernanceMCPServer:
    """Build a server from the given library, models, and oracle, with a session log."""
    log_path = Path(event_log) if event_log is not None else default_event_log_path()
    sink = sink if sink is not None else JsonlToolCallSink(log_path)
    # Save the rounds next to the event log when its path is set in the environment
    _explicit_event_log = os.environ.get("POLYCOSCI_MCP_EVENT_LOG")
    round_registry_path = (
        log_path.parent / "round_registry.json"
        if _explicit_event_log and Path(_explicit_event_log) == log_path
        else None
    )
    if adaptive_disclosure is None:
        adaptive_disclosure = (
            os.environ.get("POLYCOSCI_ADAPTIVE_DISCLOSURE") or ""
        ).strip().lower() in ("1", "true", "yes")
    return build_governance_mcp(
        oracle=oracle,
        universe=universe,
        matcher=matcher,
        surrogate=surrogate,
        training_set=training_set,
        typing_preflight=typing_preflight,
        generator=generator,
        arena_assignment=arena_assignment,
        adaptive_disclosure=adaptive_disclosure,
        adept_executor=adept_executor,
        adept_submission_authorizer=adept_submission_authorizer,
        adept_submission_reserver=adept_submission_reserver,
        adept_submission_refunder=adept_submission_refunder,
        adept_submission_ledger=adept_submission_ledger,
        adept_lane_ledger=adept_lane_ledger,
        claim_spec=claim_spec,
        claim_ladder=claim_ladder,
        sink=sink,
        budget_snapshot=budget_snapshot,
        verdict_dir=log_path.parent,
        round_registry_path=round_registry_path,
        adept_batch_registry_path=(
            Path(adept_batch_registry_path) if adept_batch_registry_path is not None else None
        ),
    )


class _SearchModeOracle:
    """Oracle of a search server: it runs no MD."""

    SEARCH_NO_ORACLE_LABEL = "infra_search_mode_no_oracle"

    # Mode that server_info reports
    SERVER_INFO_MODE = "search"

    # adept_oracle_run refuses to run
    DISABLES_CERTIFICATION = True

    def run(self, *, candidate: Any, claim_spec: Any = None) -> list:
        from .contracts import HashedArtifact, StageArtifact, StageName, StageStatus
        from .provenance import canonical_hash

        chash = str(getattr(candidate, "candidate_hash", candidate))
        return [
            StageArtifact(
                candidate_hash=chash,
                stage=StageName.APG,
                status=StageStatus.FAILED,
                failure_label=(
                    f"{self.SEARCH_NO_ORACLE_LABEL}: search mode serves no MD oracle "
                    "(no grant, no real verification)"
                ),
                artifacts=[
                    HashedArtifact(
                        name="search.no_oracle",
                        hash=canonical_hash({"candidate": chash}),
                    )
                ],
            )
        ]


class _RawMeasurementOracle(_SearchModeOracle):
    """Oracle of a raw measurement server: it does not certify."""

    SERVER_INFO_MODE = "raw"


def build_search_server(
    *,
    universe: list,
    matcher: Any,
    training_set: Any,
    arena_assignment: dict,
    surrogate: Any | None = None,
    typing_preflight: Any | None = None,
    generator: Any | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
) -> GovernanceMCPServer:
    """Build a server for searching and generating polymers, without MD."""
    return build_governed_server(
        oracle=_SearchModeOracle(),
        universe=universe,
        matcher=matcher,
        training_set=training_set,
        arena_assignment=arena_assignment,
        surrogate=surrogate,
        typing_preflight=typing_preflight,
        generator=generator,
        claim_spec=None,
        event_log=event_log,
        sink=sink,
    )


def build_raw_measurement_server(
    *,
    grant: Any,
    expected_grant_hash: str,
    universe: list,
    matcher: Any,
    training_set: Any,
    arena_assignment: dict,
    inner_oracle: Any,
    raw_measurement_properties: set[PropertyType],
    typing_preflight: Any | None = None,
    budget_ledger: Any | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    adept_batch_registry_path: Path | str | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
) -> GovernanceMCPServer:
    """Build a server for raw measurements under a grant, without certification."""
    from .loop_grant import eligible_set_hash, verify_loop_grant

    verify_loop_grant(grant, expected_hash=expected_grant_hash)
    eligible_hashes = [c.candidate_hash for c in universe]
    if eligible_set_hash(eligible_hashes) != grant.eligible_candidate_set_hash:
        raise RealModeUnavailable(
            "raw measurement mode: the loaded eligible universe does not reproduce the grant's "
            "committed eligible_candidate_set_hash — refusing to serve a different candidate set."
        )
    raw_executor = _adept_executor_from_oracle(inner_oracle)
    if raw_executor is None:
        raise RealModeUnavailable(
            "raw measurement mode: the configured oracle exposes no ADEPT executor — cannot run "
            "real raw measurements."
        )
    raw_authorizer = _raw_adept_grant_authorizer(
        grant=grant,
        expected_grant_hash=expected_grant_hash,
        eligible_candidate_hashes=eligible_hashes,
        raw_measurement_properties=raw_measurement_properties,
    )
    raw_reserver = _raw_adept_budget_reserver(grant=grant, budget_ledger=budget_ledger)
    raw_refunder = _raw_adept_budget_refunder(grant=grant, budget_ledger=budget_ledger)
    raw_ledger = _adept_submission_ledger_from_oracle(inner_oracle)

    # MD jobs used and allowed under the grant
    def _raw_budget_snapshot() -> tuple[int, int]:
        from .grant_budget import GrantBudgetLedger

        cap = int(getattr(grant, "budget_cap", 0) or 0)
        if type(budget_ledger) is not GrantBudgetLedger:
            return 0, cap
        return GrantBudgetLedger.count(budget_ledger, grant.grant_content_hash), cap

    return build_governed_server(
        oracle=_RawMeasurementOracle(),
        universe=universe,
        matcher=matcher,
        training_set=training_set,
        arena_assignment=arena_assignment,
        typing_preflight=typing_preflight,
        adept_executor=raw_executor,
        adept_submission_authorizer=raw_authorizer,
        adept_submission_reserver=raw_reserver,
        adept_submission_refunder=raw_refunder,
        adept_submission_ledger=raw_ledger,
        adept_lane_ledger=adept_lane_ledger,
        adept_batch_registry_path=adept_batch_registry_path,
        claim_spec=None,
        event_log=event_log,
        sink=sink,
        budget_snapshot=_raw_budget_snapshot,
    )


def build_grant_gated_server(
    *,
    grant: Any,
    expected_grant_hash: str,
    claim_spec: Any = None,
    claim_ladder: Any = None,
    universe: list,
    matcher: Any,
    training_set: Any,
    arena_assignment: dict,
    inner_oracle: Any,
    surrogate: Any | None = None,
    typing_preflight: Any | None = None,
    generator: Any | None = None,
    adept_executor: Any | None = None,
    adept_submission_authorizer: Callable[[Any, Any], None] | None = None,
    adept_submission_reserver: Callable[[Any, Any], None] | None = None,
    adept_submission_refunder: Callable[[Any, Any], None] | None = None,
    adept_submission_ledger: Any | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    adept_batch_registry_path: Path | str | None = None,
    raw_measurement_properties: set[PropertyType] | None = None,
    budget_used: int = 0,
    budget_ledger: Any | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
) -> GovernanceMCPServer:
    """Build a certifying server whose MD runs are checked against the grant."""
    from .gated_oracle import GrantGatedADEPTOracle
    from .ledger import claim_spec_canonical_hash, ladder_canonical_hash
    from .loop_grant import verify_loop_grant

    verify_loop_grant(grant, expected_hash=expected_grant_hash)
    # Exactly one objective, of the kind the grant allows
    if (claim_spec is None) == (claim_ladder is None):
        raise ValueError(
            "build_grant_gated_server refused: provide EXACTLY ONE of claim_spec or "
            "claim_ladder (the grant authorizes one objective shape, not both/neither)."
        )
    if claim_ladder is not None:
        if not getattr(grant, "claim_ladder_hash", None):
            raise ValueError(
                "build_grant_gated_server refused: a claim_ladder was supplied but the "
                "signed grant binds NO claim_ladder_hash — the grant does not allow an "
                "escalation ladder; re-sign a ladder grant or serve the claim_spec."
            )
        if ladder_canonical_hash(claim_ladder) != grant.claim_ladder_hash:
            raise ValueError(
                "build_grant_gated_server refused: the server's claim_ladder does not "
                "match the signed grant's claim_ladder_hash (the grant authorizes a "
                "specific sealed escalation ladder; a mismatched ladder must not serve)."
            )
        if claim_spec_canonical_hash(claim_ladder.rungs[0]) != grant.claim_spec_hash:
            raise ValueError(
                "build_grant_gated_server refused: the claim_ladder's rung 0 does not "
                "match the signed grant's claim_spec_hash (the grant file is "
                "inconsistent)."
            )
    else:
        if getattr(grant, "claim_ladder_hash", None):
            raise ValueError(
                "build_grant_gated_server refused: the signed grant binds a "
                "claim_ladder_hash (governed target escalation) but no claim_ladder was "
                "supplied — serving a single fixed claim_spec would silently degrade the "
                "authorized escalation to one rung. Set $POLYCOSCI_CLAIM_LADDER."
            )
        if claim_spec_canonical_hash(claim_spec) != grant.claim_spec_hash:
            raise ValueError(
                "build_grant_gated_server refused: the server's fixed claim_spec does not match "
                "the signed grant's claim_spec_hash (the grant authorizes a specific discovery "
                "objective; a mismatched server claim_spec must not serve)."
            )
    raw_adept_executor = adept_executor or _adept_executor_from_oracle(inner_oracle)
    raw_adept_authorizer = adept_submission_authorizer
    raw_adept_reserver = adept_submission_reserver
    raw_adept_refunder = adept_submission_refunder
    raw_adept_ledger = adept_submission_ledger or _adept_submission_ledger_from_oracle(
        inner_oracle
    )
    if raw_adept_executor is not None and raw_adept_authorizer is None:
        if raw_measurement_properties is None:
            raw_adept_executor = None
            raw_adept_reserver = None
            raw_adept_refunder = None
            raw_adept_ledger = None
        else:
            raw_adept_authorizer = _raw_adept_grant_authorizer(
                grant=grant,
                expected_grant_hash=expected_grant_hash,
                eligible_candidate_hashes=[c.candidate_hash for c in universe],
                raw_measurement_properties=raw_measurement_properties,
            )
    if raw_adept_executor is not None and raw_adept_reserver is None:
        raw_adept_reserver = _raw_adept_budget_reserver(
            grant=grant,
            budget_ledger=budget_ledger,
        )
    if raw_adept_executor is not None and raw_adept_refunder is None:
        raw_adept_refunder = _raw_adept_budget_refunder(
            grant=grant,
            budget_ledger=budget_ledger,
        )
    # Check every candidate before submission
    _bind_admission = getattr(inner_oracle, "bind_admission", None)
    if (
        callable(_bind_admission)
        and getattr(inner_oracle, "_admission", None) is None
        and matcher is not None
    ):
        from .admission import check_apg_admission

        _bind_admission(
            lambda candidate: check_apg_admission(
                candidate, matcher=matcher, typing_preflight=typing_preflight
            )
        )
    gated = GrantGatedADEPTOracle(
        inner=inner_oracle,
        grant=grant,
        eligible_candidate_hashes=[c.candidate_hash for c in universe],
        expected_grant_hash=expected_grant_hash,
        budget_used=budget_used,
        budget_ledger=budget_ledger,
        claim_ladder=claim_ladder,
    )
    return build_governed_server(
        oracle=gated,
        universe=universe,
        matcher=matcher,
        training_set=training_set,
        arena_assignment=arena_assignment,
        surrogate=surrogate,
        typing_preflight=typing_preflight,
        generator=generator,
        adept_executor=raw_adept_executor,
        adept_submission_authorizer=raw_adept_authorizer,
        adept_submission_reserver=raw_adept_reserver,
        adept_submission_refunder=raw_adept_refunder,
        adept_submission_ledger=raw_adept_ledger,
        adept_lane_ledger=adept_lane_ledger,
        adept_batch_registry_path=(
            adept_batch_registry_path if raw_adept_executor is not None else None
        ),
        claim_spec=claim_spec,
        claim_ladder=claim_ladder,
        event_log=event_log,
        sink=sink,
    )


class RealModeUnavailable(RuntimeError):
    """The server cannot start in the requested mode."""


def build_real_grant_gated_server(
    *,
    grant: Any,
    claim_spec: Any = None,
    claim_ladder: Any = None,
    universe: list,
    matcher: Any,
    training_set: Any,
    arena_assignment: dict,
    inner_oracle: Any,
    expected_grant_hash: str | None = None,
    budget_used: int = 0,
    budget_ledger: Any | None = None,
    surrogate: Any | None = None,
    typing_preflight: Any | None = None,
    generator: Any | None = None,
    adept_executor: Any | None = None,
    adept_submission_authorizer: Callable[[Any, Any], None] | None = None,
    adept_submission_reserver: Callable[[Any, Any], None] | None = None,
    adept_submission_refunder: Callable[[Any, Any], None] | None = None,
    adept_submission_ledger: Any | None = None,
    adept_lane_ledger: AdeptLaneLedger | None = None,
    adept_batch_registry_path: Path | str | None = None,
    raw_measurement_properties: set[PropertyType] | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
) -> GovernanceMCPServer:
    """Check the grant and the library, then build the certifying server."""
    from .loop_grant import eligible_set_hash, verify_loop_grant

    anchor = expected_grant_hash if expected_grant_hash is not None else grant.grant_content_hash
    verify_loop_grant(grant, expected_hash=anchor)
    runtime_set_hash = eligible_set_hash([c.candidate_hash for c in universe])
    if runtime_set_hash != grant.eligible_candidate_set_hash:
        raise RealModeUnavailable(
            "real-mode launcher refused: the configured universe does not reproduce the signed "
            "grant's eligible candidate set (eligible_set_hash mismatch) — the launcher will not "
            "serve a universe that the grant does not allow. Rebuild the universe from the exact frozen "
            "eligible set the grant was signed over."
        )
    return build_grant_gated_server(
        grant=grant,
        expected_grant_hash=anchor,
        claim_spec=claim_spec,
        claim_ladder=claim_ladder,
        universe=universe,
        matcher=matcher,
        training_set=training_set,
        arena_assignment=arena_assignment,
        inner_oracle=inner_oracle,
        surrogate=surrogate,
        typing_preflight=typing_preflight,
        generator=generator,
        adept_executor=adept_executor,
        adept_submission_authorizer=adept_submission_authorizer,
        adept_submission_reserver=adept_submission_reserver,
        adept_submission_refunder=adept_submission_refunder,
        adept_submission_ledger=adept_submission_ledger,
        adept_lane_ledger=adept_lane_ledger,
        adept_batch_registry_path=adept_batch_registry_path,
        raw_measurement_properties=raw_measurement_properties,
        budget_used=budget_used,
        budget_ledger=budget_ledger,
        event_log=event_log,
        sink=sink,
    )


def _default_run_artifact_path(env: Mapping[str, str], filename: str) -> str | None:
    """Path of a run file next to the event log, or None without an event log."""
    event_log = env.get("POLYCOSCI_MCP_EVENT_LOG")
    if not event_log:
        return None
    return str(Path(event_log).parent / filename)


def _default_adept_oracle_factory(env: Mapping[str, str]) -> Any:
    """Build the ADEPT oracle from the config file."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RealModeUnavailable(
            "real ADEPT oracle requires PyYAML to read the config file, which is not importable."
        ) from exc

    cfg_path = env.get("POLYCOSCI_CONFIG") or str(_DEFAULT_CONFIG_PATH)
    p = Path(cfg_path)
    if not p.exists():
        raise RealModeUnavailable(
            f"real ADEPT oracle requires a config file at {cfg_path} (set $POLYCOSCI_CONFIG); "
            "none found, so the server cannot start."
        )
    try:
        config = yaml.safe_load(p.read_text(encoding="utf-8"))
    except MemoryError:
        raise
    except Exception as exc:
        raise RealModeUnavailable(
            f"real ADEPT config at {cfg_path} could not be read/parsed as YAML "
            f"({type(exc).__name__}: {exc})."
        ) from exc
    if not isinstance(config, dict) or not config.get("adept"):
        raise RealModeUnavailable(
            "real ADEPT oracle requires an 'adept' section in the config file (SSH host, "
            "workflow dir, submit.sh, conda env); none found, so the server cannot start."
        )
    try:
        from .oracle_adept import ADEPTOracle
        from .submission_ledger import SubmissionLedger

        # Ledger of submitted jobs, by default next to the event log
        ledger_path = env.get("POLYCOSCI_SUBMISSION_LEDGER") or _default_run_artifact_path(
            env, "submission_ledger.json"
        )
        ledger = SubmissionLedger(ledger_path) if ledger_path else None
        return ADEPTOracle.from_config(config, submission_ledger=ledger)
    except RealModeUnavailable:
        raise
    except Exception as exc:  # pragma: no cover
        raise RealModeUnavailable(
            f"could not construct the real ADEPT oracle from {cfg_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _default_surrogate_factory(env: Mapping[str, str]) -> Any | None:
    """Build the GNN from the config file, or return None when it is not available."""
    try:
        import yaml
    except ImportError:
        return None
    cfg_path = env.get("POLYCOSCI_CONFIG") or str(_DEFAULT_CONFIG_PATH)
    p = Path(cfg_path)
    if not p.exists():
        return None
    try:
        config = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    pgmt_cfg = config.get("polygraphmt") if isinstance(config, dict) else None
    if not isinstance(pgmt_cfg, Mapping):
        return None
    # Paths in the config are relative to the config file
    pgmt = dict(pgmt_cfg)
    for key in ("src_dir", "model_dir"):
        val = pgmt.get(key)
        if val and not Path(val).is_absolute():
            pgmt[key] = str((p.parent / val).resolve())
    model_dir = pgmt.get("model_dir")
    if model_dir and not Path(model_dir).is_dir():
        return None
    try:
        from .adapters_local import PolyGraphMTSurrogate

        return PolyGraphMTSurrogate.from_config({"polygraphmt": pgmt})
    except Exception:
        return None


def _default_generator_factory(env: Mapping[str, str]) -> Any | None:
    """Build the RNN generator, or return None when it is not available."""
    try:
        from .generation_rnn import RNNGeneratorClient

        seed_raw = env.get("POLYCOSCI_RNN_SEED")
        seed = int(seed_raw) if seed_raw not in (None, "") else 0
        return RNNGeneratorClient(seed=seed)
    except Exception:
        return None


def _universe_records(uni_path: str, rows: list) -> list:
    """Build the candidate records of the library, with a cache for later starts."""
    from .adapters_local import build_candidate
    from .contracts import CandidateRecord
    from .provenance import canonical_hash

    fingerprint = hashlib.sha256(Path(uni_path).read_bytes()).hexdigest()
    cache_path = Path(f"{uni_path}.records_cache.json")
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            recs = cached.get("records") if isinstance(cached, dict) else None
            if (
                isinstance(cached, dict)
                and cached.get("source_sha256") == fingerprint
                and isinstance(recs, list)
                and len(recs) == len(rows)
            ):
                # Use a cached record only when its hash matches its content
                out = []
                for r in recs:
                    rec = CandidateRecord.model_construct(**r)
                    if (
                        canonical_hash({"source": rec.source, "canonical": rec.canonical_smiles})
                        != rec.candidate_hash
                    ):
                        raise ValueError("cache record candidate_hash does not bind its content")
                    out.append(rec)
                return out
        except Exception:
            pass
    records = [build_candidate(r["smiles"], source=r.get("source", "PI1M")) for r in rows]
    try:
        payload = {
            "source_sha256": fingerprint,
            "records": [r.model_dump() for r in records],
        }
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass
    return records


def _default_universe_builder(
    env: Mapping[str, str], grant: Any, claim_spec: Any
) -> tuple:
    """Load the library of a grant and the RDKit matcher."""
    from .adapters_local import InMemoryTrainingSet, RDKitStructureMatcher
    from .arena import Arena

    uni_path = env.get("POLYCOSCI_ELIGIBLE_UNIVERSE")
    if not uni_path or not Path(uni_path).exists():
        raise RealModeUnavailable(
            "real mode requires $POLYCOSCI_ELIGIBLE_UNIVERSE (a JSON list of the FROZEN eligible "
            "candidates the grant was signed over, each {smiles, source}); none found, so the "
            "server cannot start (a universe that is derived again may be different)."
        )
    try:
        rows = json.loads(Path(uni_path).read_text(encoding="utf-8"))
    except MemoryError:
        raise
    except Exception as exc:
        raise RealModeUnavailable(
            f"the eligible-universe sidecar at {uni_path} could not be read/parsed as JSON "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(rows, list) or not all(
        isinstance(r, dict) and "smiles" in r for r in rows
    ):
        raise RealModeUnavailable(
            "the eligible-universe sidecar must be a JSON LIST of {smiles, source} objects (each "
            "with a 'smiles' key); the server cannot start with this file."
        )
    try:
        universe = _universe_records(uni_path, rows)
    except Exception as exc:
        raise RealModeUnavailable(
            f"could not build the eligible universe from {uni_path}: {type(exc).__name__}: {exc}"
        ) from exc
    arena_assignment = {c.candidate_hash: {Arena.A} for c in universe}
    return universe, RDKitStructureMatcher(), InMemoryTrainingSet(), arena_assignment, 0


# Smallest library that counts as the full PI1M
_PI1M_ELIGIBLE_FLOOR = 100_000
_UNSET = object()


def derive_pi1m_eligible(
    env: Mapping[str, str],
    *,
    base_loader: Callable[..., tuple] | None = None,
    training_set: Any = _UNSET,
    use_cache: bool = True,
) -> list:
    """The PI1M polymers without those in the TC_MD training set."""
    from .universe_sources import load_eligible_pi1m

    if training_set is _UNSET:
        from .tc_md_training import build_tc_md_training_set

        training_set = build_tc_md_training_set()

    if base_loader is not None:
        # With a given loader, skip the cache
        return load_eligible_pi1m(training_set=training_set, base_loader=base_loader).candidates

    if use_cache:
        cached = _read_pi1m_eligible_cache(env)
        if cached is not None:
            return _guard_pi1m_floor(cached)
    # Hash the files before they are read
    fingerprint = _pi1m_source_fingerprint()
    eligible = _guard_pi1m_floor(load_eligible_pi1m(training_set=training_set).candidates)
    _write_pi1m_eligible_cache(env, eligible, fingerprint)
    return eligible


def _guard_pi1m_floor(eligible: list) -> list:
    """Refuse a library that is too small to be the full PI1M."""
    if len(eligible) < _PI1M_ELIGIBLE_FLOOR:
        raise RealModeUnavailable(
            f"real PI1M not found: only {len(eligible)} eligible candidates (the ~2,200-row demo-pool "
            "fallback, NOT full PI1M). Set $POLYCOSCI_PI1M_CSV to the full PI1M.csv (~989K eligible). "
            "The demo pool cannot be used for a real run."
        )
    return eligible


def _pi1m_universe_builder(
    env: Mapping[str, str],
    grant: Any,
    claim_spec: Any,
    *,
    base_loader: Callable[..., tuple] | None = None,
    training_set: Any = _UNSET,
) -> tuple:
    """Load the library from PI1M (``POLYCOSCI_UNIVERSE_SOURCE=pi1m``)."""
    from .adapters_local import InMemoryTrainingSet, RDKitStructureMatcher
    from .arena import Arena

    eligible = derive_pi1m_eligible(env, base_loader=base_loader, training_set=training_set)
    arena_assignment = {c.candidate_hash: {Arena.A} for c in eligible}
    return eligible, RDKitStructureMatcher(), InMemoryTrainingSet(), arena_assignment, 0


def _pi1m_eligible_cache_path(env: Mapping[str, str]) -> Path | None:
    override = env.get("POLYCOSCI_PI1M_ELIGIBLE_CACHE")
    if override:
        return Path(override)
    try:
        from .universe import resolve_pi1m_path

        return Path(f"{resolve_pi1m_path()}.eligible_cache.json")
    except Exception:
        return None


def _pi1m_source_fingerprint() -> tuple[str | None, str | None]:
    from .tc_md_training import resolve_tc_md_csv_path
    from .universe import resolve_pi1m_path

    def _sha(path: Any) -> str | None:
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except Exception:
            return None

    return _sha(resolve_pi1m_path()), _sha(resolve_tc_md_csv_path())


def _read_pi1m_eligible_cache(env: Mapping[str, str]) -> list | None:
    """Read the cached PI1M library, or return None to build it again."""
    cache_path = _pi1m_eligible_cache_path(env)
    if cache_path is None or not cache_path.exists():
        return None
    try:
        pi1m_sha, tc_sha = _pi1m_source_fingerprint()
        if pi1m_sha is None:
            return None
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not (
            isinstance(data, dict)
            and data.get("pi1m_sha") == pi1m_sha
            and data.get("tc_sha") == tc_sha
            and isinstance(data.get("records"), list)
        ):
            return None
        from .contracts import CandidateRecord
        from .provenance import canonical_hash

        out = []
        for r in data["records"]:
            rec = CandidateRecord.model_construct(**r)
            if (
                canonical_hash({"source": rec.source, "canonical": rec.canonical_smiles})
                != rec.candidate_hash
            ):
                return None
            out.append(rec)
        return out
    except Exception:
        return None


def _write_pi1m_eligible_cache(
    env: Mapping[str, str], eligible: list, fingerprint: tuple[str | None, str | None]
) -> None:
    cache_path = _pi1m_eligible_cache_path(env)
    if cache_path is None:
        return
    try:
        pi1m_sha, tc_sha = fingerprint
        payload = {
            "pi1m_sha": pi1m_sha,
            "tc_sha": tc_sha,
            "records": [c.model_dump() for c in eligible],
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass


def _search_universe_builder(
    env: Mapping[str, str], grant: Any = None, claim_spec: Any = None
) -> tuple:
    """Load the library of a search server."""
    from .adapters_local import InMemoryTrainingSet, RDKitStructureMatcher
    from .arena import Arena
    from .prepare_run import load_candidate_file

    src = str(env.get("POLYCOSCI_UNIVERSE_SOURCE", "")).strip().lower()
    if src == "pi1m":
        universe = derive_pi1m_eligible(env)
    else:
        uni_path = env.get("POLYCOSCI_ELIGIBLE_UNIVERSE")
        if uni_path:
            if not Path(uni_path).exists():
                raise RealModeUnavailable(
                    f"search mode: $POLYCOSCI_ELIGIBLE_UNIVERSE={uni_path!r} does not exist "
                    "(refusing to silently serve an EMPTY universe)."
                )
            try:
                universe = load_candidate_file(uni_path)
            except (OSError, ValueError) as exc:
                raise RealModeUnavailable(
                    f"search mode could not load $POLYCOSCI_ELIGIBLE_UNIVERSE={uni_path!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        else:
            universe = []
    matcher = RDKitStructureMatcher()
    arena_assignment = {c.candidate_hash: {Arena.A} for c in universe}
    return universe, matcher, InMemoryTrainingSet(), arena_assignment


def build_server_for_env(
    env: Mapping[str, str],
    *,
    oracle_factory: Callable[[Mapping[str, str]], Any] | None = None,
    universe_builder: Callable[[Mapping[str, str], Any, Any], tuple] | None = None,
    surrogate_factory: Callable[[Mapping[str, str]], Any] | None = None,
    generator_factory: Callable[[Mapping[str, str]], Any] | None = None,
    typing_preflight_factory: Callable[[Mapping[str, str]], Any | None] | None = None,
    event_log: Path | str | None = None,
    sink: Any | None = None,
) -> GovernanceMCPServer:
    """Build the server for the mode in ``POLYCOSCI_MCP_MODE``."""
    mode = str(env.get("POLYCOSCI_MCP_MODE", "demo")).strip().lower()
    if mode == "demo":
        return build_demo_server(event_log=event_log, sink=sink)
    typing_preflight_factory = typing_preflight_factory or _typing_preflight_from_env
    typing_preflight = typing_preflight_factory(env)
    if mode == "search":
        # Search mode
        build_universe = universe_builder or _search_universe_builder
        surrogate_factory = surrogate_factory or _default_surrogate_factory
        generator_factory = generator_factory or _default_generator_factory
        universe, matcher, training_set, arena_assignment = build_universe(env, None, None)
        return build_search_server(
            universe=universe,
            matcher=matcher,
            training_set=training_set,
            arena_assignment=arena_assignment,
            surrogate=surrogate_factory(env),
            typing_preflight=typing_preflight,
            generator=generator_factory(env),
            event_log=event_log,
            sink=sink,
        )
    if mode == "raw":
        # Raw measurement mode
        grant_path = env.get("POLYCOSCI_LOOP_GRANT")
        if not grant_path:
            raise RealModeUnavailable(
                "raw measurement mode requires $POLYCOSCI_LOOP_GRANT (a signed LoopGrant over "
                "the candidate set) — refusing to run real MD without authorization."
            )
        raw_props = _parse_raw_adept_properties(env.get("POLYCOSCI_RAW_ADEPT_PROPERTIES"))
        if not raw_props:
            raise RealModeUnavailable(
                "raw measurement mode requires $POLYCOSCI_RAW_ADEPT_PROPERTIES (a comma-separated "
                "property allow-list, e.g. 'tc,density')."
            )
        grant, anchor = _load_verified_active_grant(env, grant_path, mode="raw measurement")
        oracle_factory = oracle_factory or _default_adept_oracle_factory
        universe_builder = universe_builder or _default_universe_builder
        inner_oracle = oracle_factory(env)
        universe, matcher, training_set, arena_assignment, _budget_used = universe_builder(
            env, grant, None
        )
        from .grant_budget import GrantBudgetLedger

        budget_path = env.get("POLYCOSCI_GRANT_BUDGET") or f"{grant_path}.budget.json"
        lane_ledger_path = env.get("POLYCOSCI_ADEPT_LANE_LEDGER") or f"{grant_path}.adept_lanes.json"
        batch_registry_path = (
            env.get("POLYCOSCI_ADEPT_BATCH_REGISTRY") or f"{grant_path}.adept_batches.json"
        )
        return build_raw_measurement_server(
            grant=grant,
            expected_grant_hash=anchor or grant.grant_content_hash,
            universe=universe,
            matcher=matcher,
            training_set=training_set,
            arena_assignment=arena_assignment,
            inner_oracle=inner_oracle,
            raw_measurement_properties=raw_props,
            typing_preflight=typing_preflight,
            budget_ledger=GrantBudgetLedger(budget_path),
            adept_lane_ledger=AdeptLaneLedger(lane_ledger_path),
            adept_batch_registry_path=batch_registry_path,
            event_log=event_log,
            sink=sink,
        )
    if mode != "real":
        raise RealModeUnavailable(
            f"unknown POLYCOSCI_MCP_MODE={mode!r} (expected 'demo', 'search', 'raw', or 'real')."
        )
    grant_path = env.get("POLYCOSCI_LOOP_GRANT")
    spec_path = env.get("POLYCOSCI_CLAIM_SPEC")
    ladder_path = env.get("POLYCOSCI_CLAIM_LADDER")
    if spec_path and ladder_path:
        raise RealModeUnavailable(
            "real mode requires EXACTLY ONE of $POLYCOSCI_CLAIM_SPEC or "
            "$POLYCOSCI_CLAIM_LADDER — both are set, which is ambiguous about the "
            "objective the grant authorized. Unset one."
        )
    if not grant_path or not (spec_path or ladder_path):
        raise RealModeUnavailable(
            "real mode requires $POLYCOSCI_LOOP_GRANT (a signed LoopGrant JSON) and "
            "$POLYCOSCI_CLAIM_SPEC (the full ClaimSpec it authorized) OR "
            "$POLYCOSCI_CLAIM_LADDER (the full ClaimLadder it authorized) — refusing to "
            "fall back to the synthetic DEMO StubOracle."
        )
    # Real mode: no raw measurements on a certifying server
    if _parse_raw_adept_properties(env.get("POLYCOSCI_RAW_ADEPT_PROPERTIES")):
        raise RealModeUnavailable(
            "real (certifying) mode does not serve the raw adept_* measurement tools: "
            "blindness is STRUCTURAL — a certifying server never exposes per-candidate "
            "property values. Unset $POLYCOSCI_RAW_ADEPT_PROPERTIES here and run a "
            "separate raw server (POLYCOSCI_MCP_MODE=raw) for measurements."
        )
    from .contracts import ClaimLadder, ClaimSpec

    grant, anchor = _load_verified_active_grant(env, grant_path, mode="real")
    claim_ladder = (
        ClaimLadder.model_validate(
            json.loads(Path(ladder_path).read_text(encoding="utf-8"))
        )
        if ladder_path
        else None
    )
    claim_spec = (
        ClaimSpec.model_validate(json.loads(Path(spec_path).read_text(encoding="utf-8")))
        if spec_path
        else None
    )
    objective_spec = claim_spec if claim_spec is not None else claim_ladder.rungs[0]
    oracle_factory = oracle_factory or _default_adept_oracle_factory
    if universe_builder is None:
        _src = str(env.get("POLYCOSCI_UNIVERSE_SOURCE", "")).strip().lower()
        universe_builder = _pi1m_universe_builder if _src == "pi1m" else _default_universe_builder
    surrogate_factory = surrogate_factory or _default_surrogate_factory
    inner_oracle = oracle_factory(env)
    universe, matcher, training_set, arena_assignment, budget_used = universe_builder(
        env, grant, objective_spec
    )
    surrogate = surrogate_factory(env)
    from .grant_budget import GrantBudgetLedger

    # Run files, by default next to the grant
    budget_path = env.get("POLYCOSCI_GRANT_BUDGET") or f"{grant_path}.budget.json"
    raw_properties = None
    lane_ledger_path = env.get("POLYCOSCI_ADEPT_LANE_LEDGER") or f"{grant_path}.adept_lanes.json"
    batch_registry_path = (
        env.get("POLYCOSCI_ADEPT_BATCH_REGISTRY") or f"{grant_path}.adept_batches.json"
    )
    return build_real_grant_gated_server(
        grant=grant,
        claim_spec=claim_spec,
        claim_ladder=claim_ladder,
        universe=universe,
        matcher=matcher,
        training_set=training_set,
        arena_assignment=arena_assignment,
        inner_oracle=inner_oracle,
        expected_grant_hash=anchor or grant.grant_content_hash,
        budget_used=budget_used,
        budget_ledger=GrantBudgetLedger(budget_path),
        adept_lane_ledger=AdeptLaneLedger(lane_ledger_path),
        adept_batch_registry_path=batch_registry_path,
        raw_measurement_properties=raw_properties,
        surrogate=surrogate,
        typing_preflight=typing_preflight,
        event_log=event_log,
        sink=sink,
    )


def build_demo_server(
    *, event_log: Path | str | None = None, sink: Any | None = None
) -> GovernanceMCPServer:
    """Build the demo server, which uses made-up MD results."""
    from .adapters_local import (
        InMemoryTrainingSet,
        RDKitStructureMatcher,
        build_candidate,
    )
    from .arena import Arena
    from .loop_demo import demo_claim_spec
    from .oracle_stub import StubOracle

    universe = [build_candidate(smiles, source="DEMO") for smiles in DEMO_UNIVERSE_SMILES]
    arena_assignment = {c.candidate_hash: {Arena.A} for c in universe}
    return build_governed_server(
        oracle=StubOracle(),
        universe=universe,
        matcher=RDKitStructureMatcher(),
        training_set=InMemoryTrainingSet(),
        arena_assignment=arena_assignment,
        claim_spec=demo_claim_spec(),
        event_log=event_log,
        sink=sink,
        adaptive_disclosure=True,
    )


def _tool_list_server(mode: str, sink: Any | None) -> GovernanceMCPServer:
    """Build a server without polymers, which only gives the list of tools."""
    from .loop_demo import demo_claim_spec
    from .oracle_stub import StubOracle

    demo = partial(
        build_governed_server,
        oracle=StubOracle(),
        claim_spec=demo_claim_spec(),
        adaptive_disclosure=True,
    )
    build = build_search_server if mode == "search" else demo
    return build(universe=[], matcher=None, training_set=None, arena_assignment={}, sink=sink)


def _in_background(
    build: Callable[[], GovernanceMCPServer], install: Callable[[], None] | None
) -> Future[GovernanceMCPServer]:
    """Install the packages and build a server in a thread that ends with the program."""
    loading: Future[GovernanceMCPServer] = Future()

    def run() -> None:
        try:
            if install is not None:
                install()
            loading.set_result(build())
        except Exception as exc:  # noqa: BLE001
            loading.set_exception(exc)
            print(f"[polycosci-mcp] the server could not get ready: {exc}", file=sys.stderr, flush=True)

    threading.Thread(target=run, daemon=True).start()
    return loading


def main(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    serve: Callable[..., None] = serve_stdio,
    install: Callable[[], None] | None = None,
) -> int:
    """Build the server for the requested mode and serve it over stdio.

    ``install`` adds missing packages in the background. It works for the demo and search modes.
    """
    env = env if env is not None else os.environ
    # Fill missing settings from the config file
    env = _env_with_mcp_config(env)
    mode = str(env.get("POLYCOSCI_MCP_MODE", "demo")).strip().lower()
    # Keep a copy of this session
    audit = MCPAuditSession.create(env)
    try:
        log_path = Path(env.get("POLYCOSCI_MCP_EVENT_LOG") or default_event_log_path())
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Start with an empty event log
        log_path.write_text("", encoding="utf-8")
        # Copy the run inputs of a real or raw server
        if audit is not None and mode in ("real", "raw"):
            audit.copy_inputs(env)
        sink = audit.build_sink(log_path) if audit is not None else None
        build = partial(build_server_for_env, env, event_log=log_path, sink=sink)
        if mode == "search" or install is not None:
            # This takes longer than a client waits for the start of a server
            server = _tool_list_server(mode, sink)
            serve = partial(serve, loading=_in_background(build, install))
        else:
            server = build()
    except (RealModeUnavailable, LoopGrantVerificationError, ValueError, OSError, KeyError) as exc:
        print(
            f"[polycosci-mcp] {mode.upper()} mode UNAVAILABLE: {exc}",
            file=sys.stderr,
            flush=True,
        )
        print(
            "[polycosci-mcp] NOT falling back to the synthetic DEMO server. Exiting.",
            file=sys.stderr,
            flush=True,
        )
        if audit is not None:
            audit.mark_startup_failed(exc)
        return 2
    if mode == "real":
        label = "REAL gated-ADEPT"
    elif mode == "raw":
        label = "RAW measurement (grant-gated, no certification)"
    elif mode == "search":
        label = "SEARCH (real-data, no-MD, no-grant)"
    else:
        label = "DEMO (SYNTHETIC StubOracle)"
    print(
        f"[polycosci-mcp] {label} governance MCP server. Mirroring tool calls -> {log_path}",
        file=sys.stderr,
        flush=True,
    )
    try:
        serve(server)
    finally:
        # Write the summary
        if audit is not None:
            audit.finalize()
    return 0


def _prewarm_main(env: Mapping[str, str] | None = None) -> int:
    """Build the cache of the library before the first start."""
    env = env if env is not None else os.environ
    env = _env_with_mcp_config(env)
    uni_path = env.get("POLYCOSCI_ELIGIBLE_UNIVERSE")
    if not uni_path or not Path(uni_path).exists():
        print(
            "[polycosci-mcp] prewarm: set $POLYCOSCI_ELIGIBLE_UNIVERSE (or config mcp.eligible_universe) "
            "to the frozen eligible-universe JSON.",
            file=sys.stderr,
        )
        return 2
    try:
        rows = json.loads(Path(uni_path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[polycosci-mcp] prewarm: cannot read {uni_path}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(rows, list):
        print(
            f"[polycosci-mcp] prewarm: {uni_path} is not a JSON list of candidates.",
            file=sys.stderr,
        )
        return 2
    try:
        n = len(_universe_records(uni_path, rows))
    except Exception as exc:
        print(
            f"[polycosci-mcp] prewarm: cannot build the cache from {uni_path}: {exc}",
            file=sys.stderr,
        )
        return 2
    print(
        f"[polycosci-mcp] prewarm: cached {n} candidates -> {uni_path}.records_cache.json "
        "(real-mode server startup will now be fast).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) > 1 and sys.argv[1] == "prewarm":
        raise SystemExit(_prewarm_main())
    raise SystemExit(main())
