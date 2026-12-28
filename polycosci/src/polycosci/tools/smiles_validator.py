"""SMILES validation using RDKit."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import Descriptors


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    canonical_smiles: str | None = None
    mol_weight: float | None = None
    num_atoms: int | None = None
    has_polymer_notation: bool = False
    warnings: tuple[str, ...] = ()


def validate_smiles(smiles: str) -> ValidationResult:
    """Validate a polymer SMILES string using RDKit."""
    warnings: list[str] = []
    has_polymer = "*" in smiles

    # Write a bare * as [*]
    rdkit_smiles = re.sub(r"(?<!\[)\*(?!\])", "[*]", smiles)

    mol = Chem.MolFromSmiles(rdkit_smiles)
    if mol is None:
        return ValidationResult(
            is_valid=False,
            warnings=("RDKit could not parse SMILES",),
        )

    canonical = Chem.MolToSmiles(mol)
    num_atoms = mol.GetNumAtoms()
    mol_weight = Descriptors.MolWt(mol)

    if num_atoms < 2:
        warnings.append("Very small molecule (< 2 atoms)")
    if mol_weight > 2000:
        warnings.append(f"High molecular weight monomer ({mol_weight:.0f} Da)")
    if has_polymer and smiles.count("*") != 2:
        warnings.append(
            f"Expected 2 attachment points (*), found {smiles.count('*')}"
        )

    return ValidationResult(
        is_valid=True,
        canonical_smiles=canonical,
        mol_weight=mol_weight,
        num_atoms=num_atoms,
        has_polymer_notation=has_polymer,
        warnings=tuple(warnings),
    )
