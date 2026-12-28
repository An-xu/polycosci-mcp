"""Selection methods that are compared with the agent."""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from .contracts import CandidateRecord, ClaimSpec, SearchProgramCard
from .oracle_adept import CLAIM_TO_TYPE
from .resolver import StructureMatcher, Surrogate, TrainingSet, resolve
from .tools import (
    GNN_SCREEN_TOOLSPEC,
    RESOLVE_TOOLSPEC,
    ToolSpec,
)

_log = logging.getLogger(__name__)


@runtime_checkable
class Arm(Protocol):
    """Selects candidates."""

    name: str
    # The tool that does the selection, or None
    action_tool: ToolSpec | None

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]: ...


def _by_hash(universe: list[CandidateRecord]) -> list[CandidateRecord]:
    """The library sorted by ``candidate_hash``."""
    return sorted(universe, key=lambda c: c.candidate_hash)


def _prediction_keys(prop: str) -> tuple[str, ...]:
    """Names under which a model may return the property."""
    lowered = (prop or "").strip().lower()
    keys = [prop, lowered]
    mapped = CLAIM_TO_TYPE.get(lowered)
    if mapped is not None:
        keys.append(mapped.value)
    out: list[str] = []
    for key in keys:
        if key and key not in out:
            out.append(key)
    return tuple(out)


def screen_by_constraints(
    *,
    claim_spec: ClaimSpec,
    universe: list[CandidateRecord],
    surrogate: Surrogate,
) -> tuple[list[CandidateRecord], dict[str, object]]:
    """Keep only candidates predicted to lie inside the constraint windows."""
    windows = list(claim_spec.constraints)
    if not windows or not universe:
        return list(universe), {
            "kept": len(universe),
            "screened": 0,
            "constraint_properties": [w.property for w in windows],
        }

    keymap = {w.property: _prediction_keys(w.property) for w in windows}
    # Predict every candidate once
    predictions: dict[str, dict[str, float]] = {
        c.candidate_hash: surrogate.predict(c.smiles) for c in universe
    }

    # The model must predict every constraint property
    unscreenable = [
        w.property
        for w in windows
        if not any(
            any(key in predictions[c.candidate_hash] for key in keymap[w.property])
            for c in universe
        )
    ]
    if unscreenable:
        raise ValueError(
            "gnn_screen constraint screen: the surrogate has no prediction head for "
            f"{sorted(unscreenable)} — cannot screen by it. Remove the constraint(s) or "
            "call gnn_screen with apply_constraints=false."
        )

    survivors: list[CandidateRecord] = []
    for candidate in universe:
        prediction = predictions[candidate.candidate_hash]
        in_all_windows = True
        for window in windows:
            value = next(
                (prediction[key] for key in keymap[window.property] if key in prediction),
                None,
            )
            if value is None or not window.contains(float(value)):
                in_all_windows = False
                break
        if in_all_windows:
            survivors.append(candidate)

    return survivors, {
        "kept": len(survivors),
        "screened": len(universe) - len(survivors),
        "constraint_properties": [w.property for w in windows],
    }


class SurrogateKeyMismatch(ValueError):
    """The model does not predict the property of the claim."""

    def __init__(self, message: str, *, tried: list[str], available: set[str]) -> None:
        super().__init__(message)
        self.tried = list(tried)
        self.available = sorted(available)


class GNNGreedyArm:
    """Selects the k candidates with the highest predicted property."""

    name = "gnn_greedy"
    action_tool = GNN_SCREEN_TOOLSPEC

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]:
        keys = _prediction_keys(claim_spec.property)

        # Score every candidate once
        scores: dict[str, float] = {}
        missing = 0
        seen_keys: set[str] = set()
        for candidate in universe:
            prediction = surrogate.predict(candidate.smiles)
            seen_keys.update(prediction.keys())
            value = next(
                (prediction[key] for key in keys if key in prediction), None
            )
            if value is None:
                missing += 1
                scores[candidate.candidate_hash] = float("-inf")
            else:
                scores[candidate.candidate_hash] = float(value)

        # No candidate has a prediction
        if universe and missing == len(universe):
            raise SurrogateKeyMismatch(
                f"gnn_greedy: surrogate predictions carry NO key for claim "
                f"property {claim_spec.property!r} (tried {list(keys)}) for all "
                f"{len(universe)} candidates — surrogate output keys mismatch "
                "the claim; refusing to degrade silently to hash order",
                tried=list(keys),
                available=seen_keys,
            )
        if missing:
            _log.warning(
                "gnn_greedy: %d/%d candidates lack a prediction for %r "
                "(tried keys %s); they rank last (-inf)",
                missing,
                len(universe),
                claim_spec.property,
                list(keys),
            )

        # Highest score first
        ordered = sorted(universe, key=lambda c: c.candidate_hash)
        ordered = sorted(
            ordered, key=lambda c: scores[c.candidate_hash], reverse=True
        )
        return ordered[: max(k, 0)]


class UncertaintyArm:
    """Selects the k candidates with the highest model uncertainty."""

    name = "uncertainty"
    action_tool = None

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]:
        ordered = sorted(universe, key=lambda c: c.candidate_hash)
        ordered = sorted(
            ordered, key=lambda c: surrogate.uncertainty(c.smiles), reverse=True
        )
        return ordered[: max(k, 0)]


class DiversityArm:
    """Selects candidates at equal steps through the sorted hashes."""

    name = "diversity"
    action_tool = None

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]:
        if k <= 0 or not universe:
            return []
        ordered = _by_hash(universe)
        n = len(ordered)
        if n <= k:
            return ordered
        stride = n // k  # at least 1, because n > k
        picked = [ordered[i] for i in range(0, n, stride)]
        return picked[:k]


class RandomControlArm:
    """Selects candidates in a fixed order, in place of random sampling."""

    name = "random_control"
    action_tool = None

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]:
        if k <= 0:
            return []
        return _by_hash(universe)[:k]


class StrategistArm:
    """Selects the candidates that match a search card."""

    name = "strategist"
    action_tool = RESOLVE_TOOLSPEC

    def __init__(
        self, *, card: SearchProgramCard, matcher: StructureMatcher
    ) -> None:
        self._card = card
        self._matcher = matcher

    def select(
        self,
        *,
        claim_spec: ClaimSpec,
        universe: list[CandidateRecord],
        surrogate: Surrogate,
        training_set: TrainingSet,
        k: int,
    ) -> list[CandidateRecord]:
        if k <= 0:
            return []
        # A limit on the model uncertainty is not supported
        if self._card.selection_criterion.gnn_uncertainty_min is not None:
            raise ValueError(
                "card requests gnn_uncertainty_min, but the GNN gives no uncertainty; "
                "remove it from the card"
            )
        # Find the matching polymers
        survivors = resolve(
            card=self._card,
            universe=universe,
            matcher=self._matcher,
            surrogate=None,
            training_set=training_set,
        )
        return _by_hash(survivors)[:k]
