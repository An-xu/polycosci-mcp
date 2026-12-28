"""Builds SSH and SCP commands."""

from __future__ import annotations

from pathlib import Path


# Options with sshpass
_SSHPASS_OPTS: tuple[str, ...] = (
    "-o", "PreferredAuthentications=password",
    "-o", "PubkeyAuthentication=no",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "NumberOfPasswordPrompts=1",
)

# Options with a key
_KEY_OPTS: tuple[str, ...] = (
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=accept-new",
)


def _expand_pwd_file(password_file: str | None) -> str | None:
    """Replace ``~`` in the path; None if empty."""
    if not password_file:
        return None
    return str(Path(password_file).expanduser())


def build_ssh_cmd(
    target: str,
    remote_cmd: str,
    *,
    password_file: str | None = None,
    connect_timeout: int = 10,
) -> list[str]:
    """Build the ``ssh`` command."""
    pwd = _expand_pwd_file(password_file)
    timeout_opt = ("-o", f"ConnectTimeout={connect_timeout}")
    if pwd:
        return [
            "sshpass", "-f", pwd, "ssh",
            *_SSHPASS_OPTS,
            *timeout_opt,
            target, remote_cmd,
        ]
    return [
        "ssh",
        *_KEY_OPTS,
        *timeout_opt,
        target, remote_cmd,
    ]


def build_scp_cmd(
    source: str,
    destination: str,
    *,
    password_file: str | None = None,
    connect_timeout: int = 10,
    recursive: bool = False,
) -> list[str]:
    """Build the ``scp`` command."""
    pwd = _expand_pwd_file(password_file)
    timeout_opt = ("-o", f"ConnectTimeout={connect_timeout}")
    rflag = ["-r"] if recursive else []
    if pwd:
        return [
            "sshpass", "-f", pwd, "scp",
            *_SSHPASS_OPTS,
            *timeout_opt,
            *rflag,
            source, destination,
        ]
    return [
        "scp",
        *_KEY_OPTS,
        *timeout_opt,
        *rflag,
        source, destination,
    ]


def ssh_target(host: str, user: str | None = None) -> str:
    """``user@host``, or ``host`` without a user."""
    u = (user or "").strip()
    return f"{u}@{host}" if u else host
