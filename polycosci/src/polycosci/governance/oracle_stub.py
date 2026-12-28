"""Demo oracle: returns made-up results without running MD."""

from __future__ import annotations

import hashlib

from .contracts import (
    CandidateRecord,
    ClaimSpec,
    HashedArtifact,
    StageArtifact,
    StageName,
    StageStatus,
)

# Source name of demo results
STUB_INPUT_SOURCE = "STUB"

# Prefix of demo artifacts
_STUB_PREFIX = "stub-"

# Relative standard deviation of the demo values
_STUB_REL_STD = 0.03

# Value ranges of the demo properties
_PROPERTY_RANGES: dict[str, tuple[float, float]] = {
    "kappa": (0.10, 0.60),
    "tc": (0.10, 0.60),
    "thermal_conductivity": (0.10, 0.60),
    "tg": (250.0, 450.0),
    "glass_transition": (250.0, 450.0),
    "density": (0.85, 1.4),
    "rho": (0.85, 1.4),
}
_DEFAULT_RANGE: tuple[float, float] = (0.0, 1.0)


def _unit_float(*parts: str) -> float:
    """A fixed number in ``[0, 1)`` for the given text."""
    payload = "|".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    as_int = int.from_bytes(digest[:8], "big")
    return as_int / float(2**64)


def _map_into_range(unit: float, lo: float, hi: float) -> float:
    """Map a number in ``[0, 1)`` to ``[lo, hi]``."""
    return lo + unit * (hi - lo)


def _value_for(candidate_hash: str, prop: str) -> float:
    """The demo value of a property for a candidate."""
    lo, hi = _PROPERTY_RANGES.get(prop.strip().lower(), _DEFAULT_RANGE)
    return _map_into_range(_unit_float(candidate_hash, prop), lo, hi)


def _stub_artifact(candidate_hash: str, label: str) -> HashedArtifact:
    """An artifact that is marked as a demo one."""
    name = f"{_STUB_PREFIX}{label}"
    digest = hashlib.sha256(f"{candidate_hash}|{label}".encode("utf-8")).hexdigest()[:16]
    return HashedArtifact(name=name, hash=f"{_STUB_PREFIX}{digest}")


def _build_ok(candidate_hash: str, stage: StageName) -> StageArtifact:
    """Demo result of a build stage."""
    return StageArtifact(
        candidate_hash=candidate_hash,
        stage=stage,
        status=StageStatus.SUCCESS,
        artifacts=[_stub_artifact(candidate_hash, f"{stage.value.lower()}.data")],
        synthetic=True,
    )


class StubOracle:
    """Demo oracle with made-up results."""

    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]:
        """Return the demo results of a candidate."""
        h = candidate.candidate_hash
        prop = claim_spec.property

        # The primary property and every constraint property
        wanted: list[str] = [prop]
        for window in claim_spec.constraints:
            if window.property not in wanted:
                wanted.append(window.property)
        values: dict[str, float] = {name: _value_for(h, name) for name in wanted}

        value_stats: dict[str, float] = {f"{prop}_rel_std": _STUB_REL_STD}

        verifier = StageArtifact(
            candidate_hash=h,
            stage=StageName.FULL_VERIFIER,
            status=StageStatus.SUCCESS,
            artifacts=[_stub_artifact(h, f"{prop}.csv")],
            values=values,
            value_stats=value_stats,
            synthetic=True,
        )
        return [
            _build_ok(h, StageName.APG),
            _build_ok(h, StageName.OPT),
            verifier,
        ]

    def collect_once(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]:
        """Return the same demo results as ``run``; a demo job is always finished."""
        return self.run(candidate=candidate, claim_spec=claim_spec)
