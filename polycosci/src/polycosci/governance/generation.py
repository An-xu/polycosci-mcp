"""Makes new polymer SMILES."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import Protocol, runtime_checkable

from .adapters_local import build_candidate
from .contracts import CandidateRecord

__all__ = [
    "GeneratorClient",
    "PolymerGenerator",
    "generate",
    "GENERATION_SOURCE",
    "POLYMERIZATION_POINTS",
]

_log = logging.getLogger(__name__)

# A polymer repeat unit has two attachment points
POLYMERIZATION_POINTS = 2

# Source name of generated candidates
GENERATION_SOURCE = "generated"


@runtime_checkable
class GeneratorClient(Protocol):
    """Returns candidate SMILES."""

    def candidate_smiles(self, n: int) -> Iterable[str]: ...


# ---------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------
_BACKBONES: tuple[str, ...] = (
    "*CC(*){R}",  # vinyl  (PE/PS/PVC/PP family)
    "*CC(*)C(=O){R}",  # acrylate carbonyl  (PMMA/PMA family)
    "*OCC(*){R}",  # ether backbone
    "*CC(*)c1ccc({R})cc1",  # para-substituted styrenic
)

# Side groups for ``{R}``
_SIDE_GROUPS: tuple[str, ...] = (
    "",  # H / none
    "C",  # methyl
    "CC",  # ethyl
    "Cl",  # chloro
    "C#N",  # nitrile
    "OC",  # methoxy
    "OCC",  # ethoxy
    "c1ccccc1",  # phenyl
    "C(=O)OC",  # methyl ester
    "F",  # fluoro
)


def _expand_motif(backbone: str, side_group: str) -> str | None:
    """Put a side group into a backbone."""
    if "{R}" not in backbone:
        return backbone
    expanded = backbone.replace("{R}", side_group)
    if "()" in expanded:
        return None
    return expanded


def _deterministic_order(count: int, seed: int) -> list[int]:
    """A fixed order of ``range(count)`` for a seed."""
    if count <= 0:
        return []
    if count == 1:
        return [0]
    # The step has no common factor with count, so every index comes once
    step = 1
    for candidate in range(count - 1, 0, -1):
        if _gcd(candidate, count) == 1:
            step = candidate
            break
    start = seed % count
    return [(start + i * step) % count for i in range(count)]


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


class PolymerGenerator:
    """Combines backbones and side groups."""

    def __init__(self, *, seed: int = 0) -> None:
        self._seed = int(seed)
        # Leave out combinations that are not valid
        self._grid: tuple[str, ...] = tuple(
            expanded
            for backbone in _BACKBONES
            for side_group in _SIDE_GROUPS
            if (expanded := _expand_motif(backbone, side_group)) is not None
        )

    @property
    def capacity(self) -> int:
        """Number of combinations."""
        return len(self._grid)

    def candidate_smiles(self, n: int) -> Iterator[str]:
        """Return up to ``n`` SMILES in the order of the seed."""
        if n <= 0:
            return
        order = _deterministic_order(self.capacity, self._seed)
        for idx in order[: max(0, n)]:
            yield self._grid[idx]


class _LLMGeneratorClient:
    """Uses an LLM as the generator."""

    def __init__(self, llm_client: object, *, prompt: str) -> None:
        self._llm_client = llm_client
        self._prompt = prompt

    def candidate_smiles(self, n: int) -> Iterator[str]:
        for _ in range(max(0, n)):
            raw = self._llm_client.complete(self._prompt)  # type: ignore[attr-defined]
            yield raw.strip() if isinstance(raw, str) else ""


def _generation_prompt() -> str:
    """The prompt for the LLM."""
    return (
        "Propose ONE novel polymer repeat unit as a star-SMILES with EXACTLY two "
        "'*' polymerization points (e.g. '*CC*' for polyethylene). Output the "
        "SMILES only — no commentary, no property values."
    )


def _canonicalize_polymer(smiles: str) -> str | None:
    """Canonical SMILES, or ``None`` if it cannot be read."""
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _two_star_canonical(smiles: str) -> str | None:
    """Canonical SMILES of a polymer with two attachment points, else ``None``."""
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    canonical = _canonicalize_polymer(smiles)
    if canonical is None:
        return None
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    dummy_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0)
    if dummy_atoms != POLYMERIZATION_POINTS:
        return None
    # At least one real atom
    real_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() != 0)
    if real_atoms == 0:
        return None
    return canonical


def generate(
    n: int,
    *,
    seed: int,
    exclude: Iterable[str] | None = None,
    llm_client: object | None = None,
    generator_client: GeneratorClient | None = None,
) -> tuple[list[CandidateRecord], dict]:
    """Generate up to ``n`` new, valid polymers."""
    if llm_client is not None and generator_client is not None:
        raise ValueError(
            "generate() received BOTH llm_client and generator_client; supply "
            "at most ONE proposal source so the batch's provenance is "
            "unambiguous."
        )

    requested = max(0, int(n))
    stats = {
        "requested": requested,
        "attempted": 0,
        "valid": 0,
        "invalid": 0,
        "novel": 0,
        "duplicates": 0,
        "known": 0,
        "unmet": requested,
        "capacity_exhausted": False,
    }

    if requested == 0:
        return [], stats

    exclude_canonical = _canonical_exclude_set(exclude)

    source: GeneratorClient
    if generator_client is not None:
        source = generator_client
    elif llm_client is not None:
        source = _LLMGeneratorClient(llm_client, prompt=_generation_prompt())
    else:
        source = PolymerGenerator(seed=seed)

    records: list[CandidateRecord] = []
    seen_canonical: set[str] = set()

    for raw_smiles in source.candidate_smiles(requested):
        stats["attempted"] += 1
        canonical = _two_star_canonical(raw_smiles)
        if canonical is None:
            stats["invalid"] += 1
            continue
        stats["valid"] += 1

        if canonical in seen_canonical:
            stats["duplicates"] += 1
            continue
        seen_canonical.add(canonical)

        if canonical in exclude_canonical:
            stats["known"] += 1
            continue

        # Keep the canonical SMILES
        records.append(build_candidate(canonical, source=GENERATION_SOURCE))
        stats["novel"] += 1

    stats["unmet"] = requested - stats["attempted"]
    stats["capacity_exhausted"] = stats["attempted"] < requested
    if stats["capacity_exhausted"]:
        _log.warning(
            "generation capacity exhausted: requested=%d but only attempted=%d "
            "proposals (%d unmet); the demo motif grid is finite — surfacing the "
            "shortfall instead of silently truncating.",
            requested,
            stats["attempted"],
            stats["unmet"],
        )
    elif stats["novel"] < requested:
        # Fewer new polymers than requested
        _log.warning(
            "generation novel-delivery shortfall: requested=%d but only "
            "novel=%d delivered (invalid=%d, duplicates=%d, known=%d); the "
            "source was not exhausted — its proposals failed the quality funnel.",
            requested,
            stats["novel"],
            stats["invalid"],
            stats["duplicates"],
            stats["known"],
        )

    return records, stats


def _canonical_exclude_set(exclude: Iterable[str] | None) -> set[str]:
    """The canonical form of the SMILES to exclude."""
    if exclude is None:
        return set()

    canonical: set[str] = set()
    for smiles in exclude:
        canon = _canonicalize_polymer(smiles)
        if canon is not None:
            canonical.add(canon)
    return canonical
