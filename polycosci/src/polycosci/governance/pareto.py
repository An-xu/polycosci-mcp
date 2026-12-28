"""Finds the Pareto front of a sealed set."""

from __future__ import annotations

import math

from .certifier import SCOPE_CLAUSE, _is_md_oracle_source
from .contracts import (
    ParetoCertificate,
    ParetoDirection,
    ParetoObjective,
    ParetoPoint,
    ParetoSetMember,
)
from .provenance import canonical_hash

# Claims that a Pareto front does not support
_RELATIVE_DISALLOWED = (
    "frontier membership is relative to THIS frozen set (non-dominated within it), "
    "NOT an absolute or per-candidate certified hit"
)


def _validate_members(members: list[ParetoSetMember]) -> None:
    """Check the candidates of the set."""
    seen: set[str] = set()
    dups: set[str] = set()
    for cid in (m.candidate_id for m in members):
        if cid in seen:
            dups.add(cid)
        seen.add(cid)
    if dups:
        raise ValueError(
            f"duplicate candidate_id(s) in the Pareto set: {sorted(dups)} — a "
            "frozen set must have unique members"
        )
    for m in members:
        for prop, value in m.values.items():
            if not math.isfinite(value):
                raise ValueError(
                    f"non-finite objective value {prop}={value!r} for candidate "
                    f"{m.candidate_id!r}: NaN/inf is invalid verifier evidence and "
                    "cannot be certified or sealed reproducibly"
                )


def pareto_set_seal(
    members: list[ParetoSetMember], objectives: list[ParetoObjective]
) -> str:
    """Hash of the set."""
    _validate_members(members)
    payload = {
        "objectives": sorted([o.property, o.direction.value] for o in objectives),
        "members": sorted(
            [m.candidate_id, sorted(m.values.items()), bool(m.synthetic)]
            for m in members
        ),
    }
    return canonical_hash(payload)


def _dominates(
    a: dict[str, float], b: dict[str, float], objectives: list[ParetoObjective]
) -> bool:
    """True if ``a`` is at least as good as ``b`` in every property and better in at least one."""
    strictly_better_somewhere = False
    for o in objectives:
        av = a[o.property]
        bv = b[o.property]
        if o.direction is ParetoDirection.MAXIMIZE:
            if av < bv:
                return False
            if av > bv:
                strictly_better_somewhere = True
        else:  # MINIMIZE: lower is better
            if av > bv:
                return False
            if av < bv:
                strictly_better_somewhere = True
    return strictly_better_somewhere


def certify_pareto_frontier(
    members: list[ParetoSetMember],
    objectives: list[ParetoObjective],
    *,
    input_source: str | None = None,
) -> ParetoCertificate:
    """Find the Pareto front."""
    _validate_members(members)
    set_hash = pareto_set_seal(members, objectives)
    props = [o.property for o in objectives]

    complete: list[ParetoSetMember] = []
    excluded: list[str] = []
    for m in members:
        if all(p in m.values for p in props):
            complete.append(m)
        else:
            excluded.append(m.candidate_id)

    frontier_ids: list[str] = []
    dominated_ids: list[str] = []
    for m in complete:
        if any(
            _dominates(other.values, m.values, objectives)
            for other in complete
            if other is not m
        ):
            dominated_ids.append(m.candidate_id)
        else:
            frontier_ids.append(m.candidate_id)

    by_id = {m.candidate_id: m for m in complete}
    frontier = [
        ParetoPoint(candidate_id=cid, values=dict(by_id[cid].values))
        for cid in sorted(frontier_ids)
    ]

    # Source of the values
    is_synthetic = any(m.synthetic for m in members)
    adept = _is_md_oracle_source(input_source)
    audit_flags: list[str] = []
    disallowed: list[str] = [_RELATIVE_DISALLOWED]

    if adept and not is_synthetic:
        scope = SCOPE_CLAUSE
    else:
        if not adept:
            src = input_source.strip() if (input_source and input_source.strip()) else "non-MD"
            scope = (
                f"(input source {src}: non-ADEPT frontier, "
                "NOT certified under ADEPT verifier evidence)"
            )
            audit_flags.append(
                f"NON_MD_INPUT: input_source={src!r} is not an ADEPT verifier source; "
                "this certificate is NOT ADEPT-claim evidence"
            )
        else:
            # Demo results are not ADEPT results
            scope = (
                "(synthetic/stub oracle: non-ADEPT demo frontier, "
                "NOT certified under ADEPT verifier evidence)"
            )
        if is_synthetic:
            audit_flags.append(
                "SYNTHETIC_ORACLE: frontier computed over synthetic/stub-oracle "
                "values (demo stand-in); this certificate is NOT ADEPT-claim evidence"
            )
        disallowed.append("NOT an ADEPT-derived result")

    return ParetoCertificate(
        set_hash=set_hash,
        objectives=list(objectives),
        n_members=len(members),
        frontier=frontier,
        dominated=sorted(dominated_ids),
        excluded_missing=sorted(excluded),
        scope=scope,
        disallowed_claims=disallowed,
        audit_flags=audit_flags,
    )
