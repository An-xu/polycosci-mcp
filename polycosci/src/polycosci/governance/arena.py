"""Splits the polymers into two groups (arenas) by scaffold."""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Protocol, runtime_checkable

from .contracts import CandidateRecord


class Arena(str, Enum):
    """The two groups."""

    A = "arena_a"  # scaffold is in the training set
    B = "arena_b"  # scaffold is not in the training set


@runtime_checkable
class Scaffolder(Protocol):
    """Returns the Bemis-Murcko scaffold of a molecule."""

    def scaffold(self, canonical_smiles: str) -> str | None: ...


@runtime_checkable
class ArenaPartitioner(Protocol):
    """Assigns a candidate to one ``Arena``."""

    def assign(self, candidate: CandidateRecord) -> Arena: ...


def build_training_scaffolds(
    training_smiles: Iterable[str], scaffolder: Scaffolder
) -> frozenset[str]:
    """All scaffolds of the training set."""
    scaffolds: set[str] = set()
    for smiles in training_smiles:
        scaf = scaffolder.scaffold(smiles)
        if scaf is not None:  # "" means no rings
            scaffolds.add(scaf)
    return frozenset(scaffolds)


class ScaffoldArenaPartitioner:
    """Assigns by scaffold: arena A if it is in the training set, else arena B."""

    def __init__(
        self, training_scaffolds: frozenset[str], scaffolder: Scaffolder
    ) -> None:
        self._training_scaffolds = training_scaffolds
        self._scaffolder = scaffolder

    def assign(self, candidate: CandidateRecord) -> Arena:
        scaf = self._scaffolder.scaffold(candidate.canonical_smiles)
        if scaf is None:  # no scaffold found
            return Arena.A
        return Arena.A if scaf in self._training_scaffolds else Arena.B


def partition_universe(
    universe: Iterable[CandidateRecord], partitioner: ArenaPartitioner
) -> dict[Arena, list[CandidateRecord]]:
    """Split the polymers into ``{Arena.A: [...], Arena.B: [...]}``."""
    buckets: dict[Arena, list[CandidateRecord]] = {Arena.A: [], Arena.B: []}
    seen: set[str] = set()
    for candidate in universe:
        if candidate.candidate_hash in seen:
            raise ValueError(
                "partition_universe received a DUPLICATE candidate_hash "
                f"{candidate.candidate_hash!r}; the universe must be deduped "
                "(resolver / funnel) BEFORE partition — a dup would double-submit "
                "to the oracle and double-count the scoreboard"
            )
        seen.add(candidate.candidate_hash)
        buckets[partitioner.assign(candidate)].append(candidate)
    return buckets
