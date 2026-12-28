"""Calls an LLM through the ``codex`` or ``claude`` command line."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


__all__ = [
    "ClaudeCLIClient",
    "CodexCLIClient",
    "LLMCLIError",
    "ALLOWED_REASONING_EFFORTS",
    "build_cli_client",
    "default_cli_config",
    "effective_model_for_backend",
    "provenance_model_label",
]

# Default model
_DEFAULT_MODEL = "gpt-5.5"
_DEFAULT_BACKEND = "codex"

# Allowed reasoning effort of codex
ALLOWED_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"minimal", "low", "medium", "high", "xhigh"}
)

# Time limit in seconds
_DEFAULT_TIMEOUT_S = 600.0


class LLMCLIError(RuntimeError):
    """The command returned no usable answer."""


def default_cli_config() -> dict:
    """Default settings."""
    return {
        "backend": _DEFAULT_BACKEND,
        "model": _DEFAULT_MODEL,
        "reasoning_effort": None,
    }


def effective_model_for_backend(backend: str, model: str | None) -> str | None:
    """The model name for the chosen command."""
    if backend == "claude":
        if model is None or not str(model).strip() or model == _DEFAULT_MODEL:
            return None
        return model
    return model


def provenance_model_label(backend: str, model: str | None) -> str:
    """The model name that is recorded."""
    if backend == "codex":
        return model or _DEFAULT_MODEL
    if model:
        return f"{backend}:{model}"
    return f"{backend}:<cli-default>"


def _reject_leading_dash_prompt(prompt: str) -> None:
    """Refuse a prompt that starts with ``-``."""
    if prompt.lstrip().startswith("-"):
        raise ValueError(
            "Search-Strategist prompt may not begin with '-' (argv flag-smuggling "
            "guard); the prompt is a positional CLI argument."
        )


class CodexCLIClient:
    """Calls ``codex``."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        reasoning_effort: str | None = None,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self.model = model
        self.reasoning_effort = self._validate_reasoning_effort(reasoning_effort)
        self.timeout_s = timeout_s

    @staticmethod
    def _validate_reasoning_effort(level: str | None) -> str | None:
        """Check the reasoning effort."""
        if level is None:
            return None
        if level not in ALLOWED_REASONING_EFFORTS:
            allowed = ", ".join(sorted(ALLOWED_REASONING_EFFORTS))
            raise ValueError(
                f"unknown reasoning_effort {level!r}; expected one of "
                f"{{{allowed}}} or None (to omit the codex override)."
            )
        return level

    def _build_argv(self, *, prompt: str, out_path: Path) -> list[str]:
        """Build the ``codex`` command."""
        argv = [
            "codex",
            "exec",
            "-s",
            "read-only",
            "-m",
            self.model,
        ]
        if self.reasoning_effort is not None:
            argv += ["-c", f"model_reasoning_effort={self.reasoning_effort}"]
        argv += [
            "-o",
            str(out_path),
            "--skip-git-repo-check",
            "--",
            prompt,
        ]
        return argv

    def complete(self, prompt: str) -> str:
        """Run codex and return its answer."""
        _reject_leading_dash_prompt(prompt)
        with tempfile.TemporaryDirectory(prefix="polycosci-codex-") as tmp:
            out_path = Path(tmp) / "codex_out.txt"
            argv = self._build_argv(prompt=prompt, out_path=out_path)
            try:
                result = subprocess.run(  # noqa: S603
                    argv,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except FileNotFoundError as exc:
                raise LLMCLIError(
                    "codex CLI not found on PATH; cannot run the Search-Strategist "
                    "(install codex or select a different backend)."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise LLMCLIError(
                    f"codex CLI timed out after {self.timeout_s}s; treating as a "
                    "failed completion (no card fabricated)."
                ) from exc
            if result.returncode != 0:
                raise LLMCLIError(
                    f"codex CLI exited {result.returncode}; stderr: "
                    f"{(result.stderr or '').strip()[:500]}"
                )
            output = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
            if not output.strip():
                raise LLMCLIError(
                    "codex CLI produced no output file content; treating as a failed "
                    "completion (no card fabricated)."
                )
            return output


class ClaudeCLIClient:
    """Calls ``claude``."""

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s

    def _build_argv(self, *, prompt: str) -> list[str]:
        """Build the ``claude`` command."""
        argv = ["claude", "-p", "--output-format", "json"]
        if self.model is not None:
            argv += ["--model", self.model]
        argv += ["--", prompt]
        return argv

    @staticmethod
    def _extract_result(stdout: str) -> str:
        """The ``result`` field of the output, else the whole output."""
        try:
            envelope = json.loads(stdout)
        except (json.JSONDecodeError, ValueError):
            return stdout
        if isinstance(envelope, dict):
            result = envelope.get("result")
            if isinstance(result, str):
                return result
        return stdout

    def complete(self, prompt: str) -> str:
        """Run claude and return its answer."""
        _reject_leading_dash_prompt(prompt)
        argv = self._build_argv(prompt=prompt)
        try:
            result = subprocess.run(  # noqa: S603
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except FileNotFoundError as exc:
            raise LLMCLIError(
                "claude CLI not found on PATH; cannot run the Search-Strategist "
                "(install Claude Code or select a different backend)."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise LLMCLIError(
                f"claude CLI timed out after {self.timeout_s}s; treating as a failed "
                "completion (no card fabricated)."
            ) from exc
        if result.returncode != 0:
            raise LLMCLIError(
                f"claude CLI exited {result.returncode}; stderr: "
                f"{(result.stderr or '').strip()[:500]}"
            )
        stdout = result.stdout or ""
        if not stdout.strip():
            raise LLMCLIError(
                "claude CLI produced no stdout; treating as a failed completion "
                "(no card fabricated)."
            )
        return self._extract_result(stdout)


def build_cli_client(
    *,
    backend: str,
    model: str | None,
    reasoning_effort: str | None,
):
    """Build the client for the chosen command."""
    if backend == "codex":
        return CodexCLIClient(
            model=model or _DEFAULT_MODEL, reasoning_effort=reasoning_effort
        )
    if backend == "claude":
        # claude has no setting for the reasoning effort
        return ClaudeCLIClient(model=model)
    raise ValueError(
        f"unknown LLM backend {backend!r}; expected 'codex' or 'claude'."
    )
