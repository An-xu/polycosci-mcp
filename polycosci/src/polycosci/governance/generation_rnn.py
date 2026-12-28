"""Makes new polymer SMILES with the RNN."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Iterator
from pathlib import Path

__all__ = [
    "DEFAULT_CKPT_PATH",
    "DEFAULT_VOC_PATH",
    "RNN_GENERATOR_NAME",
    "RNNGeneratorClient",
]

# Name of this generator
RNN_GENERATOR_NAME = "rnn_prior"

# The RNN is in external/RNN
_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL_ROOT = _REPO_ROOT / "external"

DEFAULT_CKPT_PATH = _EXTERNAL_ROOT / "RNN" / "pretrained_model" / "Prior.ckpt"
DEFAULT_VOC_PATH = _EXTERNAL_ROOT / "RNN" / "pretrained_model" / "voc"

# Read size for hashing
_HASH_CHUNK_BYTES = 1024 * 1024

# Longest SMILES in tokens
_DEFAULT_MAX_LENGTH = 140


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_rnn_generator():
    """Import the RNN when it is needed."""
    root = str(_EXTERNAL_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import RNN.generator as rnn_generator

    return rnn_generator


class RNNGeneratorClient:
    """Samples SMILES from the RNN."""

    def __init__(
        self,
        *,
        ckpt_path: str | Path | None = None,
        voc_path: str | Path | None = None,
        seed: int = 0,
        temperature: float = 1.0,
        max_length: int = _DEFAULT_MAX_LENGTH,
    ) -> None:
        self._ckpt_path = (
            Path(ckpt_path) if ckpt_path is not None else DEFAULT_CKPT_PATH
        ).resolve()
        self._voc_path = (
            Path(voc_path) if voc_path is not None else DEFAULT_VOC_PATH
        ).resolve()
        if not self._ckpt_path.exists():
            raise FileNotFoundError(
                f"RNN prior checkpoint not found: {self._ckpt_path} "
                "(this repository does not include the RNN)"
            )
        if not self._voc_path.exists():
            raise FileNotFoundError(
                f"RNN vocabulary not found: {self._voc_path} "
                "(this repository does not include the RNN)"
            )

        self._temperature = float(temperature)
        if self._temperature <= 0.0:
            raise ValueError(
                f"temperature must be > 0, got {self._temperature!r} "
                "(0/negative would silently degenerate to near-argmax sampling)"
            )
        self._max_length = int(max_length)
        if self._max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {self._max_length!r}")
        self._seed = int(seed)

        # Hash of the model files
        self.ckpt_sha256: str = _sha256_file(self._ckpt_path)
        self.voc_sha256: str = _sha256_file(self._voc_path)

        # Loaded at the first call
        self._model = None
        self._voc = None

    @property
    def seed(self) -> int:
        return self._seed

    def with_seed(self, seed: int) -> "RNNGeneratorClient":
        """A copy with another seed."""
        seed = int(seed)
        if seed == self._seed:
            return self
        clone = object.__new__(RNNGeneratorClient)
        clone.__dict__.update(self.__dict__)
        clone._seed = seed
        return clone

    @property
    def temperature(self) -> float:
        return self._temperature

    def provenance(self) -> dict:
        """Name, files, hashes, and settings of this generator."""
        return {
            "generator": RNN_GENERATOR_NAME,
            "ckpt_path": str(self._ckpt_path),
            "voc_path": str(self._voc_path),
            "ckpt_sha256": self.ckpt_sha256,
            "voc_sha256": self.voc_sha256,
            "seed": self._seed,
            "temperature": self._temperature,
            "max_length": self._max_length,
            "device": "cpu",
        }

    def _load(self):
        """Load the model once."""
        if self._model is None:
            # The files must be unchanged
            ckpt_now = _sha256_file(self._ckpt_path)
            voc_now = _sha256_file(self._voc_path)
            if ckpt_now != self.ckpt_sha256 or voc_now != self.voc_sha256:
                raise RuntimeError(
                    "RNN prior provenance mismatch: checkpoint/vocab sha256 on "
                    "disk no longer matches the values recorded at construction "
                    f"(ckpt {self.ckpt_sha256[:12]}… -> {ckpt_now[:12]}…, "
                    f"voc {self.voc_sha256[:12]}… -> {voc_now[:12]}…). Refusing "
                    "to sample — candidates must never carry provenance for "
                    "bytes that did not generate them."
                )
            import torch

            if torch.cuda.is_available():
                raise RuntimeError(
                    "RNNGeneratorClient runs on the CPU only, so that the same seed "
                    "gives the same molecules (the RNN code moves tensors to CUDA "
                    "when available). Hide the "
                    "GPU (e.g. CUDA_VISIBLE_DEVICES='') to use this generator."
                )
            rnn_generator = _import_rnn_generator()
            self._model, self._voc = rnn_generator.load_rnn_model(
                self._ckpt_path,
                self._voc_path,
                content_key=f"{self.ckpt_sha256}:{self.voc_sha256}",
            )
        return self._model, self._voc

    def candidate_smiles(self, n: int) -> Iterator[str]:
        """Return ``n`` SMILES."""
        count = max(0, int(n))
        if count == 0:
            return iter(())

        model, voc = self._load()
        rnn_generator = _import_rnn_generator()
        import torch

        # Set the seed and restore the old state afterwards
        rng_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(self._seed)
            smiles = rnn_generator.generate_smiles(
                model,
                voc,
                count,
                self._max_length,
                temperature=self._temperature,
            )
        finally:
            torch.random.set_rng_state(rng_state)
        return iter(smiles)
