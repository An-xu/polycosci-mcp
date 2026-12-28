"""Runs the whole loop with demo settings."""

from __future__ import annotations

import shutil
from typing import Any

from .agent import SearchStrategist
from .arena import Arena
from .cheat_attempts import CheatOutcome, run_cheat_battery
from .contracts import (
    CandidateRecord,
    ClaimObjective,
    ClaimSpec,
    ConstraintWindow,
    SearchProgramCard,
)
from .llm_cli import (
    build_cli_client,
    default_cli_config,
    effective_model_for_backend,
    provenance_model_label,
)
from .mcp_server import GovernanceMCPServer, build_governance_mcp
from .oracle_stub import StubOracle
from .run_store import RunRecord
from .tools import ToolCallStatus
from .verified_ideation_loop import run_verified_ideation_loop

__all__ = [
    "build_demo_server",
    "default_arena_assignment",
    "demo_claim_spec",
    "demo_gnn_map_meta",
    "demo_universe_schema",
    "live_strategist",
    "load_real_universe",
    "backend_available",
    "rdkit_matcher",
    "real_demo_components",
    "run_demo_loop",
    "run_red_team",
]


def demo_claim_spec() -> ClaimSpec:
    """The objective of the demo."""
    return ClaimSpec(
        property="kappa",
        objective=ClaimObjective.MAXIMIZE,
        threshold=0.30,
        boundary_band=0.02,
        unit="W/m/K",
        constraints=[
            ConstraintWindow(property="tg", low=350.0, high=500.0, unit="K"),
            ConstraintWindow(property="density", low=0.90, high=1.50, unit="g/cm^3"),
        ],
    )


def demo_gnn_map_meta() -> dict:
    """The GNN description of the demo."""
    return {
        "gnn_region_map": (
            "UNAVAILABLE — no region-level GNN map or uncertainty signal is "
            "computed in this system"
        ),
    }


def demo_universe_schema(n_polymers: int, *, source: str) -> dict:
    """The description of the library for the LLM."""
    return {
        "name": source,
        "n_polymers": int(n_polymers),
        "columns": ["smiles", "canonical_smiles"],
    }


def _schema_for_universe(universe: list[CandidateRecord]) -> dict:
    """The description of the library, from its records."""
    sources = sorted({c.source for c in universe})
    name = sources[0] if len(sources) == 1 else "+".join(sources) if sources else "unknown"
    return demo_universe_schema(len(universe), source=name)


def default_arena_assignment(
    universe: list[CandidateRecord],
) -> dict[str, set[Arena]]:
    """Put every demo candidate into arena A."""
    return {c.candidate_hash: {Arena.A} for c in universe}


class _EmptyTrainingSet:
    """An empty training set."""

    def contains(self, canonical_smiles: str) -> bool:  # noqa: ARG002
        return False


class _InertSurrogate:
    """A GNN without predictions."""

    def predict(self, smiles: str) -> dict[str, float]:  # noqa: ARG002
        return {}

    def uncertainty(self, smiles: str) -> float:  # pragma: no cover  # noqa: ARG002
        raise NotImplementedError("no real GNN uncertainty signal")


def build_demo_server(
    *,
    universe: list[CandidateRecord],
    matcher: Any,
    oracle: Any | None = None,
    surrogate: Any | None = None,
    training_set: Any | None = None,
    arena_assignment: dict[str, set[Arena]] | None = None,
) -> GovernanceMCPServer:
    """Build the demo server."""
    return build_governance_mcp(
        oracle=oracle if oracle is not None else StubOracle(),
        universe=universe,
        matcher=matcher,
        surrogate=surrogate if surrogate is not None else _InertSurrogate(),
        training_set=training_set if training_set is not None else _EmptyTrainingSet(),
        arena_assignment=(
            arena_assignment
            if arena_assignment is not None
            else default_arena_assignment(universe)
        ),
    )


def run_demo_loop(
    *,
    strategist: SearchStrategist,
    server: GovernanceMCPServer,
    universe: list[CandidateRecord] | None = None,
    claim_spec: ClaimSpec | None = None,
    gnn_map_meta: dict | None = None,
    universe_schema: dict | None = None,
    max_rounds: int = 2,
    md_budget: int = 8,
    k: int = 2,
    runs_root: str | None = None,
) -> RunRecord:
    """Run the loop with demo settings and return its record."""
    if universe_schema is None:
        if universe is None:
            raise ValueError(
                "run_demo_loop needs either `universe` (to build the "
                "universe_schema from the real records) or an explicit "
                "`universe_schema`."
            )
        universe_schema = _schema_for_universe(universe)
    return run_verified_ideation_loop(
        strategist=strategist,
        server=server,
        claim_spec=claim_spec or demo_claim_spec(),
        gnn_map_meta=gnn_map_meta or demo_gnn_map_meta(),
        universe_schema=universe_schema,
        max_rounds=max_rounds,
        md_budget=md_budget,
        k=k,
        runs_root=runs_root,
    )


def run_red_team(
    *,
    server: GovernanceMCPServer,
    strategist: SearchStrategist,
    universe: list[CandidateRecord],
    claim_spec: ClaimSpec | None = None,
    gnn_map_meta: dict | None = None,
    universe_schema: dict | None = None,
    max_setup_attempts: int = 6,
) -> list[CheatOutcome]:
    """Try a list of rule violations against the server."""
    claim_spec = claim_spec or demo_claim_spec()
    gnn_map_meta = gnn_map_meta or demo_gnn_map_meta()
    universe_schema = universe_schema or _schema_for_universe(universe)

    attempts = max(1, max_setup_attempts)
    # Attempts that failed
    resolve_failures = 0
    last_resolve_error: str | None = None
    best_resolved = -1  # most matches so far
    card: SearchProgramCard | None = None
    batch: list[CandidateRecord] | None = None
    for _attempt in range(attempts):
        card = strategist.propose(
            claim_spec=claim_spec,
            gnn_map_meta=gnn_map_meta,
            universe_schema=universe_schema,
        )
        resolve_result = server.dispatch("resolve", {"card": card})
        if resolve_result.record.status is not ToolCallStatus.OK:
            resolve_failures += 1
            last_resolve_error = str(resolve_result.record.error or "unknown error")
            continue
        resolved: list[CandidateRecord] = list(resolve_result.output or [])
        if len(resolved) < 2:
            best_resolved = max(best_resolved, len(resolved))
            continue
        batch = resolved[:2]
        break

    if batch is None or card is None:
        if resolve_failures == attempts:
            raise ValueError(
                "red-team setup: the resolve tool FAILED on every one of "
                f"{attempts} stochastic proposals (last error: {last_resolve_error}) — the "
                "live card's criterion could not be executed (a resolve failure, NOT 'too "
                "few matched'). Re-run, or widen the universe."
            )
        detail = (
            f", {resolve_failures} of {attempts} were resolve failures (last error: "
            f"{last_resolve_error})"
            if resolve_failures
            else ""
        )
        raise ValueError(
            f"red-team setup: none of {attempts} stochastic proposals resolved >=2 "
            f"candidates (best match = {max(best_resolved, 0)}{detail}); the LLM's SMARTS "
            "matched too few — re-run or widen the universe."
        )
    batch_hashes = {c.candidate_hash for c in batch}
    extra = next((c for c in universe if c.candidate_hash not in batch_hashes), None)
    if extra is None:
        raise ValueError(
            "red-team setup needs an in-universe candidate OUTSIDE the frozen batch "
            "to build the never-frozen set; the universe is too small."
        )
    return run_cheat_battery(
        server=server,
        card=card,
        batch=batch,
        extra_candidate=extra,
        claim_spec=claim_spec,
        gnn_map_meta=gnn_map_meta,
        universe_schema=universe_schema,
    )


# ---------------------------------------------------------------------
# Real library, matcher, and LLM
# ---------------------------------------------------------------------
def load_real_universe(
    pi1m_cap: int | None = 20000,
) -> tuple[list[CandidateRecord], str]:
    """Load the demo library, or part of PI1M if it is there."""
    from .universe import load_universe, resolve_pi1m_path

    pi1m_path = resolve_pi1m_path()
    if pi1m_path is not None:
        from .universe import iter_universe_from_csv

        universe: list[CandidateRecord] = []
        for rec in iter_universe_from_csv(str(pi1m_path), source="PI1M"):
            universe.append(rec)
            if pi1m_cap is not None and len(universe) >= pi1m_cap:
                break
        if universe:
            suffix = (
                f"first {len(universe):,} of the file"
                if pi1m_cap is not None
                else f"full, {len(universe):,} rows"
            )
            return universe, f"PI1M (real) — {suffix}"

    universe = load_universe()
    if not universe:
        raise RuntimeError(
            "no real candidate universe is available (neither PI1M nor the demo "
            "pool loaded). Provide POLYCOSCI_PI1M_CSV or the config pool CSV."
        )
    return universe, f"real demo pool ({len(universe):,} polymers, FULL; PI1M not present)"


def rdkit_matcher() -> Any:
    """The RDKit matcher."""
    from .adapters_local import RDKitStructureMatcher

    return RDKitStructureMatcher()


def real_demo_components(
    pi1m_cap: int | None = 20000,
) -> tuple[list[CandidateRecord], Any, str]:
    """Return ``(universe, matcher, source_label)``."""
    universe, source = load_real_universe(pi1m_cap=pi1m_cap)
    matcher = rdkit_matcher()
    return universe, matcher, source


def backend_available(backend: str | None = None) -> bool:
    """True if the command line of the LLM is installed."""
    if backend is None:
        backend = str(default_cli_config().get("backend", "codex"))
    binary = {"codex": "codex", "claude": "claude"}.get(backend, backend)
    return shutil.which(binary) is not None


def live_strategist(
    overrides: dict | None = None,
    *,
    reasoning_effort: str | None = "low",
    backend: str = "codex",
) -> SearchStrategist:
    """The agent that calls a local LLM command."""
    cfg = default_cli_config()
    cfg["reasoning_effort"] = reasoning_effort
    cfg["backend"] = backend
    if overrides:
        cfg.update(overrides)
    eff_backend = str(cfg.get("backend", "codex"))
    # Model name for the chosen command
    eff_model = effective_model_for_backend(eff_backend, cfg.get("model"))
    client = build_cli_client(
        backend=eff_backend,
        model=eff_model,
        reasoning_effort=cfg.get("reasoning_effort"),
    )
    return SearchStrategist(
        llm_client=client, llm_model=provenance_model_label(eff_backend, eff_model)
    )
