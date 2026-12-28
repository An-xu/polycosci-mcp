"""RDKit, the GNN, and the training set behind the interfaces of the server."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Sequence
from typing import Any

from .certifier import DECLARED_MD_FIDELITY
from .contracts import CandidateRecord
from .provenance import canonical_hash
from .admission import EmbedDryRunResult
from .resolver import TypingDryRunResult

__all__ = [
    "RDKitStructureMatcher",
    "RDKitScaffolder",
    "PolyGraphMTSurrogate",
    "MockUncertaintySurrogate",
    "PysimmTypingDryRunCommand",
    "InMemoryTrainingSet",
    "build_candidate",
    "UNCERTAINTY_UNAVAILABLE_MSG",
    "MD_FIDELITY_NAME",
]

# Fidelity name of MD
MD_FIDELITY_NAME = DECLARED_MD_FIDELITY

UNCERTAINTY_UNAVAILABLE_MSG = (
    "PolyGraphMT exposes point predictions only; GNN uncertainty is NOT "
    "available locally. Refusing to fabricate an uncertainty. Use resolve() with "
    "gnn_uncertainty_min=None, or MockUncertaintySurrogate (for tests only)."
)


def _to_rdkit_smiles(smiles: str) -> str:
    """Write ``*`` as ``[*]`` for RDKit."""
    return smiles.replace("*", "[*]")


class RDKitStructureMatcher:
    """Finds substructures with RDKit."""

    def __init__(self) -> None:
        from rdkit import Chem  # noqa: F401
        from rdkit import RDLogger

        # No RDKit messages
        RDLogger.DisableLog("rdApp.*")
        self._Chem = Chem

    def validate_smarts(self, smarts: str) -> None:
        """Raise an error if the SMARTS cannot be read."""
        if not smarts or not smarts.strip():
            raise ValueError(
                "card contains an EMPTY substructure SMARTS pattern; the "
                "selection criterion was NOT executed (refusing to scan the "
                "universe with an unevaluable pattern)"
            )
        if self._Chem.MolFromSmarts(smarts) is None:
            raise ValueError(
                f"card contains an unparseable substructure SMARTS {smarts!r}; "
                "the selection criterion was NOT executed (an empty pool from "
                "a bad pattern must never read as 'no such motif in the "
                "universe')"
            )

    def matches(self, smiles: str, smarts: str) -> bool:
        if not smarts or not smarts.strip():
            return False
        mol = self._Chem.MolFromSmiles(_to_rdkit_smiles(smiles))
        if mol is None:
            return False
        patt = self._Chem.MolFromSmarts(smarts)
        if patt is None:
            return False
        return mol.HasSubstructMatch(patt)


class RDKitEmbedPreflight:
    """Tests with RDKit whether a 3D structure can be made."""

    def __init__(self) -> None:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        self._Chem = Chem
        self._AllChem = AllChem

    def check(self, candidate: CandidateRecord) -> EmbedDryRunResult:
        # Replace the attachment points with tritium
        smiles = candidate.canonical_smiles.replace("[*]", "[3H]").replace("*", "[3H]")
        try:
            mol = self._Chem.MolFromSmiles(smiles)
            if mol is None:
                return EmbedDryRunResult(ok=False, reason="unparseable_smiles")
            mol = self._Chem.AddHs(mol)
            params = self._AllChem.ETKDGv3()
            params.randomSeed = 0xF00D  # fixed seed
            if self._AllChem.EmbedMolecule(mol, params) < 0:
                return EmbedDryRunResult(ok=False, reason="etkdg_no_conformer")
        except Exception as exc:  # noqa: BLE001
            return EmbedDryRunResult(ok=False, reason=f"embed_error:{type(exc).__name__}")
        return EmbedDryRunResult(ok=True)


class RDKitScaffolder:
    """Bemis-Murcko scaffolds from RDKit."""

    def __init__(self) -> None:
        from rdkit import Chem
        from rdkit import RDLogger
        from rdkit.Chem.Scaffolds import MurckoScaffold

        RDLogger.DisableLog("rdApp.*")
        self._Chem = Chem
        self._Murcko = MurckoScaffold

    def scaffold(self, canonical_smiles: str) -> str | None:
        mol = self._Chem.MolFromSmiles(canonical_smiles)
        if mol is None:
            return None
        try:
            scaf = self._Murcko.GetScaffoldForMol(mol)
            return self._Chem.MolToSmiles(scaf)  # "" for a molecule without rings
        except Exception:
            return None


class PolyGraphMTSurrogate:
    """PolyGraphMT predictions."""

    def __init__(
        self,
        *,
        screener: Any,
        targets: list[str] | None = None,
        fidelity: str = MD_FIDELITY_NAME,
    ) -> None:
        self._screener = screener
        self._targets = list(targets) if targets is not None else None
        self._fidelity = fidelity

    @classmethod
    def from_config(cls, config: dict) -> "PolyGraphMTSurrogate":
        """Build it from the ``polygraphmt`` block of the config."""
        from polycosci.tools.polygraphmt_wrapper import PolyGraphMTScreener

        pgmt_cfg = config.get("polygraphmt", config)
        screener = PolyGraphMTScreener(pgmt_cfg)
        return cls(screener=screener, targets=pgmt_cfg.get("targets"))

    def uncertainty(self, smiles: str) -> float:  # noqa: ARG002
        raise NotImplementedError(UNCERTAINTY_UNAVAILABLE_MSG)

    def predict(self, smiles: str) -> dict[str, float]:
        results = self._screener.predict(
            [smiles], targets=self._targets, fidelity=self._fidelity
        )
        return dict(results.get(smiles, {}))


class MockUncertaintySurrogate:
    """Made-up uncertainties for tests."""

    def uncertainty(self, smiles: str) -> float:
        digest = hashlib.sha256(smiles.encode("utf-8")).digest()
        # First 8 bytes as a number in [0, 1]
        as_int = int.from_bytes(digest[:8], "big")
        return as_int / float(2**64 - 1)

    def predict(self, smiles: str) -> dict[str, float]:  # noqa: ARG002
        raise NotImplementedError(
            "MockUncertaintySurrogate is for tests only; it gives no property "
            "predictions."
        )


class PysimmTypingDryRunCommand:
    """Runs the atom-typing check as a separate command."""

    def __init__(self, command: Sequence[str], *, timeout_sec: float = 30.0) -> None:
        self._command = [str(part) for part in command if str(part)]
        if not self._command:
            raise ValueError("pysimm typing dry-run command is empty")
        self._timeout_sec = float(timeout_sec)

    def check(self, candidate: CandidateRecord) -> TypingDryRunResult:
        env = os.environ.copy()
        env.update(
            {
                "POLYCOSCI_TYPING_CANDIDATE_ID": candidate.candidate_id,
                "POLYCOSCI_TYPING_CANDIDATE_HASH": candidate.candidate_hash,
                "POLYCOSCI_TYPING_CANONICAL_SMILES": candidate.canonical_smiles,
            }
        )
        try:
            proc = subprocess.run(
                [*self._command, candidate.canonical_smiles],
                env=env,
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return TypingDryRunResult(
                ok=False,
                reason=f"pysimm typing dry-run timed out after {self._timeout_sec:g}s",
            )
        except OSError as exc:
            return TypingDryRunResult(
                ok=False,
                reason=f"pysimm typing dry-run could not start: {type(exc).__name__}",
            )
        if proc.returncode == 0:
            return TypingDryRunResult(ok=True)
        reason = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return TypingDryRunResult(ok=False, reason=reason[:500])


class InMemoryTrainingSet:
    """A set of canonical SMILES."""

    def __init__(self, canonical_smiles: set[str] | None = None) -> None:
        self._members: set[str] = set(canonical_smiles or set())

    @classmethod
    def from_smiles(cls, smiles_iter: list[str]) -> "InMemoryTrainingSet":
        """Build the set from SMILES; SMILES that cannot be read are left out."""
        from polycosci.tools.smiles_validator import validate_smiles

        members: set[str] = set()
        for smiles in smiles_iter:
            result = validate_smiles(smiles)
            if result.is_valid and result.canonical_smiles is not None:
                members.add(result.canonical_smiles)
        return cls(members)

    def contains(self, canonical_smiles: str) -> bool:
        return canonical_smiles in self._members

    def __len__(self) -> int:
        return len(self._members)


def build_candidate(
    smiles: str,
    *,
    source: str = "PI1M",
    candidate_id: str | None = None,
) -> CandidateRecord:
    """Build a ``CandidateRecord`` from a SMILES."""
    from polycosci.tools.smiles_validator import validate_smiles

    result = validate_smiles(smiles)
    if not result.is_valid or result.canonical_smiles is None:
        raise ValueError(
            f"cannot ground unparseable SMILES into a CandidateRecord: {smiles!r}"
        )

    canonical = result.canonical_smiles
    candidate_hash = canonical_hash({"source": source, "canonical": canonical})
    cid = candidate_id if candidate_id is not None else f"cand-{candidate_hash[:12]}"

    return CandidateRecord(
        candidate_id=cid,
        smiles=smiles,
        canonical_smiles=canonical,
        source=source,
        candidate_hash=candidate_hash,
    )
