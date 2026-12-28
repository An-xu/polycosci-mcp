"""Runs ADEPT on the cluster over SSH and SGE.

It writes the SMILES, submits the job with ``qsub``, checks it with ``qstat``, and reads the
result files.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
import random
import re
import shlex
import time
from datetime import datetime, timezone
from typing import Any, Literal

try:
    import paramiko
except ImportError:
    paramiko = None  # type: ignore[assignment]

from polycosci.schemas.messages import (
    ComputedProperty,
    PropertyType,
    PROPERTY_TO_RESULT_FILE,
)
from polycosci.tools.ssh_helpers import build_ssh_cmd, ssh_target

logger = logging.getLogger(__name__)

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_JOB_STATE_RE = re.compile(r"^\s*job_state\s*[:=]\s*(\S+)", re.MULTILINE)


# Allowed characters of an extra qsub option
_SGE_EXTRA_ARG_RE = re.compile(r"^[A-Za-z0-9_=!()|&*?.,:\[\]/+-]{1,200}$")


def _parse_sge_job_state(qstat_j_output: str) -> str | None:
    """The job state in the output of ``qstat -j <id>``."""
    m = _JOB_STATE_RE.search(qstat_j_output or "")
    return m.group(1) if m else None


def _extract_sge_state_from_qstat(qstat_u_output: str, job_id: str) -> str | None:
    """The state code of a job in the output of ``qstat -u <user>``."""
    target = str(job_id).strip()
    for raw in (qstat_u_output or "").splitlines():
        cols = raw.split()
        if not cols or cols[0] != target:
            continue
        # A job row has at least 5 columns
        if len(cols) < 5:
            return None
        return cols[4]
    return None


# Value column of each result file
_VALUE_COLUMN_BY_FILE: dict[str, str] = {
    "TC_MD.csv": "TC",
    "TG_MD.csv": "TG",
    "RHO_MD.csv": "RHO",
    "RG_MD.csv": "RG",
    "CP_MD.csv": "CP",
    "DC_MD.csv": "DC",
    "RI_MD.csv": "RI",
    "VISC_MD.csv": "VISC",
    "K_MD.csv": "K(GPa)",
    "G_MD.csv": "G(GPa)",
    "E_MD.csv": "E(GPa)",
    "HOMO_DFT.csv": "HOMO",
    "LUMO_DFT.csv": "LUMO",
    "BANDGAP_DFT.csv": "BANDGAP",
}

# Unit of each property
_UNITS: dict[PropertyType, str] = {
    PropertyType.TC: "W/m*K",
    PropertyType.TG: "K",
    PropertyType.DENSITY: "g/cm^3",
    PropertyType.RG: "A",
    PropertyType.CP: "J/(mol*K)",
    PropertyType.DC: "",
    PropertyType.RI: "",
    PropertyType.VISC: "Pa*s",
    PropertyType.BULK_MOD: "GPa",
    PropertyType.SHEAR_MOD: "GPa",
    PropertyType.YOUNG_MOD: "GPa",
    PropertyType.HOMO: "eV",
    PropertyType.LUMO: "eV",
    PropertyType.BANDGAP: "eV",
}


def _parse_value_from_csv_text(
    csv_text: str,
    pid: str,
    value_column: str,
    *,
    job_id: str | None = None,
    run_pid: str | None = None,
    run_pid_trusted: bool = True,
    allow_legacy_match: bool = False,
) -> tuple[float | None, float | None]:
    """Read ``(value, std)`` of one run from an ADEPT result file."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None:
        return None, None

    # Column names, ignoring case
    lower_map = {f.strip().lower(): f for f in reader.fieldnames}
    pid_key = lower_map.get("pid")
    if pid_key is None:
        return None, None
    run_pid_key = lower_map.get("run_pid")
    job_id_key = lower_map.get("job_id")

    # Find the value column
    val_key: str | None = None
    for candidate in (value_column, value_column.lower(), value_column.upper()):
        if candidate in reader.fieldnames:
            val_key = candidate
            break
    if val_key is None:
        # Otherwise take the first column that does not identify the run
        provenance_names = {
            "pid", "smiles", "run_pid", "canonical_pid", "job_id", "job_ts_utc",
        }
        for f in reader.fieldnames:
            if f.strip().lower() not in provenance_names:
                val_key = f
                break
    if val_key is None:
        return None, None

    std_key: str | None = None
    for candidate in ("STD", "std", "Std"):
        if candidate in reader.fieldnames:
            std_key = candidate
            break

    def _row_matches(row: dict[str, str]) -> bool:
        row_job_id = (row.get(job_id_key) or "").strip() if job_id_key else ""
        row_run_pid = (row.get(run_pid_key) or "").strip() if run_pid_key else ""

        if job_id is not None:
            # The row must belong to this job
            has_provenance = bool(row_job_id or row_run_pid)
            if not has_provenance:
                return False
            if job_id and row_job_id == job_id:
                return True
            # The same run may have a new job ID
            if run_pid_trusted and run_pid and row_run_pid == run_pid:
                return True
            return False

        # Without a job ID, compare the polymer ID
        if not allow_legacy_match:
            return False
        row_pid = (row.get(pid_key) or "").strip()
        return row_pid == pid

    for row in reader:
        if not _row_matches(row):
            continue
        raw_val = (row.get(val_key) or "").strip()
        match = FLOAT_RE.search(raw_val)
        value = float(match.group(0)) if match else None

        std_val: float | None = None
        if std_key is not None:
            raw_std = (row.get(std_key) or "").strip()
            m = FLOAT_RE.search(raw_std)
            std_val = float(m.group(0)) if m else None

        return value, std_val

    return None, None


# ---------------------------------------------------------------------
# Sort failures: cluster or simulation
# ---------------------------------------------------------------------

_INFRA_MARKERS: tuple[str, ...] = (
    "ssh_askpass",
    "permission denied (publickey",
    "could not resolve hostname",
    "temporary failure in name resolution",
    "connection timed out",
    "connection reset by peer",
    "broken pipe",
    "network is unreachable",
    "no route to host",
    "kex_exchange_identification",
    "qsub failed (rc=255)",
    "unable to read script file",
    "could not find the submission script",
    "submit.sh: no such file",
    "submit.sh not found",
    "cannot open submit.sh",
    "no error log found for job_id=",
    "maintenance",
    "infrastructure:",
    # From SubmitPersistError
    "durable persist",
    "orphan cleanup",
)

# Words in stderr that show a failed job
_FATAL_STDERR_KEYWORDS: tuple[str, ...] = (
    "segfault", "killed", "aborted", "fatal", "traceback",
)


def _stderr_indicates_fatal(text: str) -> bool:
    """True if stderr shows a failed job."""
    low = text.lower()
    return any(kw in low for kw in _FATAL_STDERR_KEYWORDS)


_MD_RUNTIME_MARKERS: tuple[str, ...] = (
    "[fatal] apg failed",
    "cannot proceed without amorphous polymer structure",
    "not enough values to unpack",
    "ring perception",
    "atom typing failed",
    "lost atoms",
    "bond atoms missing",
    "shake/rattle failed",
    "lammps",
)

# Words in stdout that show a failed job
_STDOUT_FATAL_MARKERS: tuple[str, ...] = ("[fatal]",)

# The number nan
_NAN_VALUE_RE = re.compile(r"(?<![a-z0-9])nan(?![a-z0-9])")


def _is_infra_failure(
    *,
    error_text: str | None,
    submit_rc: int | None,
    last_sge_state: str | None,
) -> bool:
    """True if a failure came from the cluster and not from the simulation."""
    text = (error_text or "").lower()

    for marker in _MD_RUNTIME_MARKERS:
        if marker in text:
            return False
    if _NAN_VALUE_RE.search(text):
        return False

    if submit_rc is not None and submit_rc != 0:
        return True

    if last_sge_state and "E" in last_sge_state.upper():
        return True

    for marker in _INFRA_MARKERS:
        if marker in text:
            return True

    return False


class SubmitPersistError(RuntimeError):
    """The submitted job could not be saved, so it was deleted."""


class SSHProbeTimeout(RuntimeError):
    """An SSH command took too long."""


class ADEPTWrapper:
    """Runs ADEPT jobs on a remote cluster."""

    def __init__(
        self,
        config: dict,
        store: "Any | None" = None,
        run_id: str | None = None,
    ) -> None:
        self._host: str = config.get("ssh_host", "crc")
        self._user: str | None = config.get("ssh_user")
        _pf = config.get("ssh_password_file")
        self._password_file: str | None = str(Path(_pf).expanduser()) if _pf else None
        self._remote_adept_dir: str = config.get("remote_adept_dir", "~/Private/POLYMER_WORKFLOW")
        self._sge_queue: str = config.get("sge_queue", "hpc")
        self._sge_pe: str = config.get("sge_pe", "mpi-48")
        self._sge_slots: int = config.get("sge_slots", 48)
        # Name of the submit script
        self._submit_script: str = config.get("submit_script", "submit.sh")
        # Extra qsub options
        self._sge_extra_args: tuple[str, ...] = self._validate_sge_extra_args(
            config.get("sge_extra_args")
        )
        self._poll_interval: int = config.get("poll_interval_seconds", 60)
        self._max_poll_hours: int = config.get("max_poll_hours", 48)
        # Job registry: job_id -> {run_pid, original_pid, submit_ts}
        self._jobs: dict[str, dict[str, str]] = {}
        # Number of checks since the job left qstat without results
        self._grace_polls: dict[str, int] = {}
        self._max_grace_polls: int = int(config.get("max_grace_polls", 30))
        # How often qstat -j said that the job does not exist
        self._offqueue_confirms: dict[str, int] = {}
        self._off_queue_confirmations: int = max(
            2, int(config.get("off_queue_confirmations", 3))
        )
        # Optional store of job states
        self._store = store
        self._run_id = run_id

        # Use sshpass with a password file, else paramiko
        self._use_sshpass = self._password_file is not None
        if not self._use_sshpass and paramiko is None:
            raise ImportError(
                "paramiko is required for ADEPTWrapper without ssh_password_file. "
                "Install with: pip install paramiko"
            )

    # ---------------------------------------------------------------------
    # Save job states
    # ---------------------------------------------------------------------

    def _persist_job(self, job_id: str, **fields: Any) -> None:
        """Save the job state if there is a store; ignore database errors."""
        import sqlite3 as _sqlite3
        store = getattr(self, "_store", None)
        run_id = getattr(self, "_run_id", None)
        if store is None or run_id is None:
            return
        try:
            store.upsert_job(job_id, run_id, **fields)
        except _sqlite3.Error:
            logger.warning(
                "StateStore.upsert_job sqlite error for %s (non-fatal)",
                job_id, exc_info=True,
            )

    def _persist_job_mandatory(self, job_id: str, **fields: Any) -> None:
        """Save a new job, or raise an error if that fails."""
        import sqlite3 as _sqlite3
        import time as _time
        if self._store is None or self._run_id is None:
            return
        max_attempts = 5
        backoff = 0.5  # exponential: 0.5, 1.0, 2.0, 4.0, 8.0
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                self._store.upsert_job(job_id, self._run_id, **fields)
                return
            except _sqlite3.OperationalError as exc:
                last_exc = exc
                if "locked" in str(exc).lower() and attempt < max_attempts - 1:
                    logger.warning(
                        "StateStore busy persisting job %s (attempt %d/%d); "
                        "retry in %.1fs",
                        job_id, attempt + 1, max_attempts, backoff,
                    )
                    _time.sleep(backoff)
                    backoff *= 2
                    continue
                raise SubmitPersistError(
                    f"Failed durable persist for SGE job {job_id} after "
                    f"{attempt + 1} attempt(s): {exc!r}. orphan cleanup "
                    "required by caller (qdel)."
                ) from exc
            except _sqlite3.Error as exc:
                last_exc = exc
                raise SubmitPersistError(
                    f"Failed durable persist for SGE job {job_id}: {exc!r}. "
                    "orphan cleanup required by caller (qdel)."
                ) from exc
        raise SubmitPersistError(
            f"Failed durable persist for SGE job {job_id}: {last_exc!r}"
        )

    def qdel(self, job_id: str) -> None:
        """Delete a job on the cluster with ``qdel``."""
        try:
            client = self._connect()
            try:
                self._run(client, f"qdel {int(job_id)}")
                logger.warning("qdel %s succeeded (orphan cleanup)", job_id)
            finally:
                self._close(client)
        except Exception:  # noqa: BLE001
            logger.error(
                "qdel %s failed (the job may still be running on the cluster)",
                job_id, exc_info=True,
            )

    # ------------------------------------------------------------------ #
    #  SSH helpers (supports both sshpass and paramiko)
    # ------------------------------------------------------------------ #

    def _connect(self):
        """Open an SSH connection; return None when sshpass is used."""
        if self._use_sshpass:
            return None  # sshpass connects for every command
        client = paramiko.SSHClient()
        # Accept only known hosts
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        connect_kwargs: dict = {"hostname": self._host}
        if self._user:
            connect_kwargs["username"] = self._user
        client.connect(**connect_kwargs)
        return client

    @staticmethod
    def _validate_sge_extra_args(value: object) -> tuple[str, ...]:
        """Check the ``sge_extra_args`` of the config."""
        if value is None:
            return ()
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValueError(
                "sge_extra_args must be a list of qsub tokens, e.g. ['-l', 'h=!(node1|node2)']"
            )
        out: list[str] = []
        for tok in value:
            if not isinstance(tok, str) or not _SGE_EXTRA_ARG_RE.fullmatch(tok):
                raise ValueError(
                    f"sge_extra_args token {tok!r} is not allowed: one qsub token per item, "
                    "letters/digits/=!()|&*?.,:[]/+- only, no whitespace or shell metacharacters"
                )
            out.append(tok)
        return tuple(out)

    def _sge_extra_args_str(self) -> str:
        """The extra qsub options, quoted for the shell."""
        if not self._sge_extra_args:
            return ""
        return " ".join(shlex.quote(t) for t in self._sge_extra_args) + " "

    def _run(self, client, cmd: str) -> tuple[str, str, int]:
        """Run a command on the cluster and return ``(stdout, stderr, rc)``."""
        login_cmd = f"bash -lc {shlex.quote(cmd)}"
        if self._use_sshpass:
            return self._run_sshpass(login_cmd)
        _, stdout_ch, stderr_ch = client.exec_command(login_cmd)
        rc = stdout_ch.channel.recv_exit_status()
        return stdout_ch.read().decode(), stderr_ch.read().decode(), rc

    def _run_sshpass(self, cmd: str) -> tuple[str, str, int]:
        """Run a command with sshpass and ssh."""
        import subprocess

        full_cmd = build_ssh_cmd(
            target=ssh_target(self._host, self._user),
            remote_cmd=cmd,
            password_file=self._password_file,
        )
        try:
            result = subprocess.run(
                full_cmd, capture_output=True, text=True, timeout=300,
            )
        except subprocess.TimeoutExpired as exc:
            raise SSHProbeTimeout(
                f"ssh probe timed out after 300s: {cmd[:80]}"
            ) from exc
        return result.stdout, result.stderr, result.returncode

    def _close(self, client) -> None:
        """Close the SSH connection."""
        if client is not None:
            client.close()

    # Names of the charge methods that ADEPT reports
    _REALIZED_METHOD_MAP: dict[str, str] = {
        "rdkit_gasteiger": "GASTEIGER",
        "gasteiger": "GASTEIGER",
        "resp": "RESP",
    }

    def get_realized_charge_method(self, pid: str, job_id: str) -> str | None:
        """The charge method that ADEPT really used."""
        info = self._jobs.get(job_id)
        if not isinstance(info, dict) or info.get("run_pid_trusted") is False:
            return None
        run_pid = info.get("run_pid")
        if not (isinstance(run_pid, str) and run_pid.strip()):
            return None
        run_pid = run_pid.strip()
        import shlex

        path = (
            f"{self._remote_adept_dir}/POLYMER_DATA/MODEL/"
            f"{run_pid}/{run_pid}_realized_charge_method.dat"
        )
        client = self._connect()
        try:
            out, _err, rc = self._run(client, f"cat {shlex.quote(path)} 2>/dev/null")
        finally:
            self._close(client)
        if rc != 0 or not out.strip():
            return None
        raw = out.strip().splitlines()[0].strip().lower()
        if not raw:
            return None
        return self._REALIZED_METHOD_MAP.get(raw, raw)

    def _stage_smiles_d(self, client, run_pid: str, smiles: str) -> None:
        """Write the SMILES file of one run."""
        adept = self._remote_adept_dir
        smi_path = f"{adept}/SMILES.d/{run_pid}.smi"
        try:
            if self._use_sshpass:
                import shlex

                safe = shlex.quote(smiles)
                _, err, rc = self._run(
                    client,
                    f"mkdir -p {adept}/SMILES.d && "
                    f"printf '%s\\n' {safe} > {shlex.quote(smi_path)}",
                )
                if rc != 0:
                    raise RuntimeError(err.strip() or f"rc={rc}")
            else:
                sftp = client.open_sftp()
                try:
                    resolved = smi_path
                    if resolved.startswith("~/"):
                        home = sftp.normalize(".")
                        resolved = home + smi_path[1:]
                    parent = resolved.rsplit("/", 1)[0]
                    try:
                        sftp.stat(parent)
                    except FileNotFoundError:
                        sftp.mkdir(parent)
                    with sftp.open(resolved, "w") as fh:
                        fh.write(f"{smiles}\n".encode("utf-8"))
                finally:
                    sftp.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "SMILES.d staging failed for %s (%s); the job falls back to the "
                "shared SMILES.csv row",
                run_pid,
                exc,
            )

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    @staticmethod
    def _make_run_pid(pid: str) -> str:
        """Make a unique ID for this run."""
        import uuid
        suffix = uuid.uuid4().hex[:8]
        return f"{pid}_{suffix}"

    @staticmethod
    def _sanitize_pid(pid: str) -> str:
        """Allow only letters, digits, and underscores in an ID."""
        if not re.fullmatch(r"[A-Za-z0-9_]+", pid):
            raise ValueError(f"Invalid PID (must be alphanumeric): {pid!r}")
        return pid

    @staticmethod
    def _sanitize_smiles(smiles: str) -> str:
        """Allow only SMILES characters."""
        # SMILES characters, without the comma
        if not re.fullmatch(r"[A-Za-z0-9()\[\]{}=#\-/+*.@\\:%]+", smiles):
            raise ValueError(
                f"SMILES contains characters outside the allowed set: {smiles!r}"
            )
        return smiles

    def submit(
        self,
        pid: str,
        smiles: str,
        toggles: dict[str, int],
        charge_method: str = "GASTEIGER",
    ) -> str:
        """Write the SMILES to the cluster and submit the job with ``qsub``."""
        self._sanitize_pid(pid)
        smiles = self._sanitize_smiles(smiles)

        # Unique ID of this run
        run_pid = self._make_run_pid(pid)
        self._sanitize_pid(run_pid)

        client = self._connect()
        try:
            adept = self._remote_adept_dir
            csv_path = f"{adept}/SMILES.csv"

            # Write the polymer into SMILES.csv
            if self._use_sshpass:
                # With sshpass
                import shlex
                safe_line = shlex.quote(f"{run_pid},{smiles}")
                _, hdr_err, hdr_rc = self._run(
                    client,
                    f"test -f {csv_path} || printf 'PID,SMILES\\n' > {csv_path}",
                )
                if hdr_rc != 0:
                    raise RuntimeError(
                        "infrastructure: remote SMILES.csv header create failed "
                        f"(rc={hdr_rc}): {hdr_err.strip()} — not submitting"
                    )
                _, app_err, app_rc = self._run(
                    client,
                    f"printf '%s\\n' {safe_line} >> {csv_path}",
                )
                if app_rc != 0:
                    raise RuntimeError(
                        "infrastructure: remote SMILES.csv append failed "
                        f"(rc={app_rc}): {app_err.strip()} — qsub NOT attempted, "
                        "no orphan job"
                    )
            else:
                # With paramiko
                sftp = client.open_sftp()
                try:
                    # Replace ~ with the home folder
                    resolved_csv = csv_path
                    if resolved_csv.startswith("~/"):
                        home = sftp.normalize(".")
                        resolved_csv = home + csv_path[1:]
                    # Write the header first
                    try:
                        sftp.stat(resolved_csv)
                    except FileNotFoundError:
                        with sftp.open(resolved_csv, "w") as fh:
                            fh.write(b"PID,SMILES\n")
                    # Add the new line
                    with sftp.open(resolved_csv, "a") as fh:
                        fh.write(f"{run_pid},{smiles}\n".encode("utf-8"))
                finally:
                    sftp.close()
            logger.info("Appended run-scoped PID=%s to remote SMILES.csv", run_pid)
            # Also write the file of this run
            self._stage_smiles_d(client, run_pid, smiles)

            # Environment variables of the job
            env_parts: list[str] = [f"PID={run_pid}"]
            for toggle_name, toggle_val in toggles.items():
                safe_name = re.sub(r"[^A-Za-z0-9_]", "", toggle_name)
                env_parts.append(f"{safe_name}={int(toggle_val)}")
            if charge_method in ("RESP", "GASTEIGER"):
                env_parts.append(f"CHARGE_METHOD={charge_method}")
            env_str = ",".join(env_parts)

            # Make sure that Log_Files exists
            self._run(client, f"mkdir -p {adept}/Log_Files")

            # Submit
            qsub_cmd = (
                f"cd {adept} && "
                f"qsub -v {env_str} "
                f"-pe {self._sge_pe} {self._sge_slots} "
                f"-q {self._sge_queue} "
                f"{self._sge_extra_args_str()}"
                f"{shlex.quote(self._submit_script)}"
            )
            out, err, rc = self._run(client, qsub_cmd)

            if rc != 0:
                raise RuntimeError(
                    f"qsub failed (rc={rc}): {err.strip() or out.strip()}"
                )

            match = re.search(r"Your job (\d+)", out)
            if match is None:
                raise RuntimeError(f"Could not parse job ID from qsub output: {out}")
            job_id = match.group(1)
            # Remember the job
            submit_ts_iso = datetime.now(tz=timezone.utc).isoformat()
            try:
                remote_ts_out, _, _ = self._run(
                    client, "date -u +%Y-%m-%dT%H:%M:%S%z"
                )
                remote_ts = remote_ts_out.strip() or submit_ts_iso
            except Exception:  # noqa: BLE001
                remote_ts = submit_ts_iso
            self._jobs[job_id] = {
                "run_pid": run_pid,
                "original_pid": pid,
                "submit_ts": submit_ts_iso,
                "submit_ts_remote": remote_ts,
            }
            # Save the job; if that fails, delete it on the cluster
            try:
                self._persist_job_mandatory(
                    job_id,
                    pid=pid, run_pid=run_pid, smiles=smiles,
                    status="submitted", stage="qw",
                    submitted_at=submit_ts_iso,
                    # Charge method that was sent
                    charge_method=(
                        charge_method
                        if charge_method in ("RESP", "GASTEIGER")
                        else None
                    ),
                )
            except SubmitPersistError as persist_exc:
                logger.error(
                    "Durable persist for SGE job %s failed; attempting "
                    "qdel to avoid orphan: %s",
                    job_id, persist_exc,
                )
                self.qdel(job_id)
                # Forget the deleted job
                self._jobs.pop(job_id, None)
                raise
            logger.info(
                "Submitted SGE job %s: run_pid=%s original_pid=%s at %s "
                "(remote clock %s)",
                job_id, run_pid, pid, submit_ts_iso, remote_ts,
            )
            return job_id
        finally:
            self._close(client)

    def poll_status(
        self,
        job_id: str,
        pid: str | None = None,
        *,
        required_properties: list[PropertyType] | None = None,
        run_pid: str | None = None,
    ) -> Literal["queued", "running", "completed", "failed"]:
        """Check the state of a job: queued, running, completed, or failed."""
        client = self._connect()
        try:
            # One row per job with its state
            user = self._user or "$USER"
            cmd = f"qstat -u {user}"
            out, _, rc = self._run(client, cmd)
            state = _extract_sge_state_from_qstat(out, job_id) if rc == 0 else None

            # Remember the last state
            if job_id in self._jobs and state is not None:
                self._jobs[job_id]["last_sge_state"] = state
            # Save the state
            poll_fields: dict[str, Any] = {
                "last_polled": datetime.now(tz=timezone.utc).isoformat(),
            }
            if state is not None:
                poll_fields["stage"] = state
            self._persist_job(job_id, **poll_fields)

            if state is not None:
                # The job is still in the queue
                self._grace_polls.pop(job_id, None)
                self._offqueue_confirms.pop(job_id, None)
                if "E" in state:
                    logger.error(
                        "Job %s: SGE reports error state %r", job_id, state,
                    )
                    self._persist_job(
                        job_id, status="failed",
                        completed_at=datetime.now(tz=timezone.utc).isoformat(),
                    )
                    return "failed"
                first = state[0] if state else ""
                if first in ("q", "h", "s"):
                    return "queued"
                if first in ("r", "t", "R"):
                    return "running"
                # Unknown state: keep checking
                return "running"

            # The job has left the queue
            adept = self._remote_adept_dir

            # Look for a result row of this run
            job_info = self._jobs.get(job_id, {})
            resolved_run_pid = run_pid or job_info.get("run_pid", pid or "")
            results_dir = f"{adept}/POLYMER_DATA/RESULTS"

            provenance_tokens: list[str] = []
            if resolved_run_pid:
                provenance_tokens.append(resolved_run_pid)
            if job_id:
                provenance_tokens.append(job_id)

            # Result files that must have a row
            expected_csvs: list[str] = []
            unmapped_properties = False
            if required_properties:
                seen: set[str] = set()
                for prop in required_properties:
                    csv_name = PROPERTY_TO_RESULT_FILE.get(prop)
                    if csv_name is None:
                        # No result file for this property
                        unmapped_properties = True
                        continue
                    if csv_name not in seen:
                        seen.add(csv_name)
                        expected_csvs.append(csv_name)

            if expected_csvs:
                # Every file needs a row of this run
                def _csv_has_token(csv_name: str) -> bool:
                    for token in provenance_tokens:
                        grep_cmd = (
                            f"grep -l ',{token},' "
                            f"{results_dir}/{csv_name} 2>/dev/null | head -1"
                        )
                        out, _, _ = self._run(client, grep_cmd)
                        if out.strip():
                            return True
                    return False

                if all(_csv_has_token(name) for name in expected_csvs):
                    self._grace_polls.pop(job_id, None)
                    self._persist_job(
                        job_id, status="completed",
                        completed_at=datetime.now(tz=timezone.utc).isoformat(),
                    )
                    return "completed"
            elif not required_properties or unmapped_properties:
                # Otherwise one file with a row is enough
                for token in provenance_tokens:
                    grep_cmd = (
                        f"grep -l ',{token},' {results_dir}/*.csv "
                        f"2>/dev/null | head -1"
                    )
                    out, _, _ = self._run(client, grep_cmd)
                    if out.strip():
                        self._grace_polls.pop(job_id, None)
                        self._persist_job(
                            job_id, status="completed",
                            completed_at=datetime.now(tz=timezone.utc).isoformat(),
                        )
                        return "completed"

            # Look for "Workflow complete" in the log
            marker_out, _, _ = self._run(
                client,
                f"grep -l 'Workflow complete' "
                f"{adept}/Log_Files/*o{job_id}* 2>/dev/null | head -1",
            )
            if marker_out.strip():
                logger.warning(
                    "Job %s: left qstat, workflow-complete marker present but no "
                    "result row for the requested properties — declaring failed",
                    job_id,
                )
                self._grace_polls.pop(job_id, None)
                self._persist_job(
                    job_id, status="failed",
                    completed_at=datetime.now(tz=timezone.utc).isoformat(),
                )
                return "failed"

            # Look for an error in stdout
            stdout_tail, _, _ = self._run(
                client,
                f"cat {adept}/Log_Files/*o{job_id}* 2>/dev/null | tail -40",
            )
            _low_out = stdout_tail.lower()
            if any(m in _low_out for m in _STDOUT_FATAL_MARKERS) or (
                "status marker written" in _low_out and "_fail" in _low_out
            ):
                logger.warning(
                    "Job %s: left qstat with a stdout FATAL/_FAIL marker and no result "
                    "row — declaring failed (first probe, durable)",
                    job_id,
                )
                self._grace_polls.pop(job_id, None)
                self._persist_job(
                    job_id, status="failed",
                    completed_at=datetime.now(tz=timezone.utc).isoformat(),
                )
                return "failed"

            # Look for an error in stderr
            err_log_out, _, _ = self._run(
                client,
                f"cat {adept}/Log_Files/*e{job_id}* 2>/dev/null | tail -20",
            )
            # Count this check
            grace_count = self._grace_polls.get(job_id, 0) + 1
            self._grace_polls[job_id] = grace_count

            if (
                grace_count >= 2
                and err_log_out.strip()
                and _stderr_indicates_fatal(err_log_out)
            ):
                self._persist_job(
                    job_id, status="failed",
                    completed_at=datetime.now(tz=timezone.utc).isoformat(),
                )
                return "failed"

            # Ask whether the job still exists
            qj_out, qj_err, qj_rc = self._run(
                client, f"qstat -j {shlex.quote(str(job_id))}"
            )
            if "do not exist" in f"{qj_out}\n{qj_err}".lower():
                confirms = self._offqueue_confirms.get(job_id, 0) + 1
                self._offqueue_confirms[job_id] = confirms
                if confirms >= self._off_queue_confirmations:
                    logger.warning(
                        "Job %s: scheduler confirms the job no longer exists "
                        "(%d/%d probes), no results and no markers — declaring "
                        "failed (markerless silent death)",
                        job_id, confirms, self._off_queue_confirmations,
                    )
                    self._grace_polls.pop(job_id, None)
                    self._offqueue_confirms.pop(job_id, None)
                    self._persist_job(
                        job_id, status="failed",
                        completed_at=datetime.now(tz=timezone.utc).isoformat(),
                    )
                    return "failed"
            elif qj_rc == 0 and qj_out.strip():
                logger.info(
                    "Job %s: absent from `qstat -u` but `qstat -j` reports it — "
                    "alive (row-parsing miss); resetting off-queue counters",
                    job_id,
                )
                self._grace_polls.pop(job_id, None)
                self._offqueue_confirms.pop(job_id, None)
                return "running"

            if grace_count >= self._max_grace_polls:
                logger.warning(
                    "Job %s: left qstat, no results after %d grace polls — declaring failed",
                    job_id, grace_count,
                )
                self._persist_job(
                    job_id, status="failed",
                    completed_at=datetime.now(tz=timezone.utc).isoformat(),
                )
                return "failed"

            logger.info(
                "Job %s: left qstat, no results yet — grace poll %d/%d",
                job_id, grace_count, self._max_grace_polls,
            )
            return "running"
        finally:
            self._close(client)

    def _resolve_run_pid(self, pid: str, job_id: str | None = None) -> str:
        """The run ID of a job."""
        if job_id and job_id in self._jobs:
            return self._jobs[job_id]["run_pid"]
        if job_id:
            raise RuntimeError(
                f"Job {job_id} not found in ADEPT job registry. "
                f"Cannot resolve run_pid — results may belong to a different run. "
                f"Pass run_pid explicitly if recovering after restart."
            )
        return pid

    def _recover_run_pid_from_log(self, job_id: str | None) -> str | None:
        """Find the run ID of a job in its log."""
        if not job_id:
            return None
        client = self._connect()
        try:
            out, _, rc = self._run(
                client,
                "grep -h -o 'Workflow complete for PID=[A-Za-z0-9._-]*' "
                f"{self._remote_adept_dir}/Log_Files/*o{job_id}* 2>/dev/null | head -1",
            )
        finally:
            self._close(client)
        if rc != 0 or not out.strip():
            return None
        _, sep, tail = out.strip().rpartition("PID=")
        return tail if sep and tail else None

    def get_results(
        self,
        pid: str,
        properties: list[PropertyType],
        *,
        job_id: str | None = None,
        run_pid: str | None = None,
        allow_legacy_match: bool = False,
    ) -> dict[str, ComputedProperty]:
        """Read the results of a job."""
        try:
            lookup_pid = run_pid or self._resolve_run_pid(pid, job_id)
        except RuntimeError:
            # After a restart, find the run ID in the log
            recovered = self._recover_run_pid_from_log(job_id)
            if not recovered:
                raise
            entry = self._jobs.setdefault(job_id, {})
            entry["run_pid"] = recovered
            entry["run_pid_trusted"] = False
            lookup_pid = recovered
            # Then a row must match the job ID
            run_pid_trusted = False
        else:
            if run_pid is None and job_id:
                run_pid_trusted = bool(
                    self._jobs.get(job_id, {}).get("run_pid_trusted", True)
                )
            else:
                run_pid_trusted = True
        job_info = self._jobs.get(job_id, {}) if job_id else {}
        resolved_run_pid = run_pid or job_info.get("run_pid") or lookup_pid

        client = self._connect()
        try:
            results: dict[str, ComputedProperty] = {}
            adept = self._remote_adept_dir
            results_dir = f"{adept}/POLYMER_DATA/RESULTS"

            for prop in properties:
                filename = PROPERTY_TO_RESULT_FILE.get(prop)
                if filename is None:
                    continue
                csv_path = f"{results_dir}/{filename}"

                value: float | None = None
                std: float | None = None
                for attempt in range(3):
                    out, _, rc = self._run(client, f"cat {csv_path} 2>/dev/null")
                    if rc != 0 or not out.strip():
                        if attempt < 2:
                            time.sleep(10)
                            continue
                        results[prop.value] = ComputedProperty(
                            property_type=prop,
                            value=None,
                            unit=_UNITS.get(prop, ""),
                            source_file=filename,
                            quality_note="Result file not found",
                        )
                        break

                    val_col = _VALUE_COLUMN_BY_FILE.get(filename, "")
                    value, std = _parse_value_from_csv_text(
                        out, lookup_pid, val_col,
                        job_id=job_id,
                        run_pid=resolved_run_pid,
                        run_pid_trusted=run_pid_trusted,
                        allow_legacy_match=allow_legacy_match,
                    )
                    if value is not None:
                        break
                    if attempt < 2:
                        logger.info(
                            "get_results: %s row for job_id=%s/run_pid=%s "
                            "not visible yet — fetch-grace retry %d/3",
                            filename, job_id, resolved_run_pid, attempt + 1,
                        )
                        time.sleep(10)
                else:
                    pass

                if prop.value not in results:
                    if value is None:
                        note = (
                            f"No provenance-matched row for job_id={job_id} / "
                            f"run_pid={resolved_run_pid} in {filename}"
                        )
                    else:
                        note = None
                    results[prop.value] = ComputedProperty(
                        property_type=prop,
                        value=value,
                        std=std,
                        unit=_UNITS.get(prop, ""),
                        source_file=filename,
                        quality_note=note,
                    )

            return results
        finally:
            self._close(client)

    def get_error_log(self, pid: str, job_id: str) -> str:
        """Read the stderr and stdout logs of a job."""
        client = self._connect()
        try:
            adept = self._remote_adept_dir
            # Log names: submit.sh.{e|o}<JOB_ID>[.<TASK_ID>]
            stderr_files: list[str] = []
            stdout_files: list[str] = []
            for stream, sink in (("e", stderr_files), ("o", stdout_files)):
                glob_out, _, _ = self._run(
                    client,
                    f"ls {adept}/Log_Files/*{stream}{job_id}* 2>/dev/null",
                )
                for line in glob_out.strip().splitlines():
                    path = line.strip()
                    if path:
                        sink.append(path)

            def _read_all(paths: list[str]) -> str:
                parts: list[str] = []
                for path in paths:
                    out, _, rc = self._run(
                        client, f"cat {path} 2>/dev/null"
                    )
                    if rc == 0 and out.strip():
                        parts.append(f"--- {path} ---\n{out.strip()}\n")
                return "\n".join(parts)

            stderr_blob = _read_all(stderr_files)
            stdout_blob = _read_all(stdout_files)

            if not stderr_blob and not stdout_blob:
                return f"No error log found for job_id={job_id}, pid={pid}"

            sections: list[str] = []
            if stderr_blob:
                sections.append("=== STDERR ===\n" + stderr_blob)
            if stdout_blob:
                sections.append("=== STDOUT ===\n" + stdout_blob)
            return "\n".join(sections)
        finally:
            self._close(client)


# ---------------------------------------------------------------------
# Mock wrapper for tests without a cluster
# ---------------------------------------------------------------------

# Realistic mock values for common polymer properties
_MOCK_PROPERTY_VALUES: dict[PropertyType, tuple[float, float, str]] = {
    # (value, std, unit)
    PropertyType.TC: (0.22, 0.03, "W/m*K"),
    PropertyType.TG: (373.0, 12.0, "K"),
    PropertyType.DENSITY: (1.14, 0.02, "g/cm^3"),
    PropertyType.RG: (18.5, 1.2, "A"),
    PropertyType.CP: (1450.0, 50.0, "J/(mol*K)"),
    PropertyType.DC: (3.2, 0.15, ""),
    PropertyType.RI: (1.52, 0.01, ""),
    PropertyType.VISC: (0.85, 0.1, "Pa*s"),
    PropertyType.BULK_MOD: (3.8, 0.3, "GPa"),
    PropertyType.SHEAR_MOD: (1.2, 0.15, "GPa"),
    PropertyType.YOUNG_MOD: (3.3, 0.4, "GPa"),
    PropertyType.HOMO: (-6.1, 0.05, "eV"),
    PropertyType.LUMO: (-1.8, 0.05, "eV"),
    PropertyType.BANDGAP: (4.3, 0.1, "eV"),
}

_MOCK_JOB_COUNTER = 0


class MockADEPTWrapper:
    """Returns made-up results without a cluster."""

    def __init__(self, config: dict) -> None:
        self._config = config
        self._submitted_jobs: dict[str, str] = {}  # job_id -> pid
        self._completed_jobs: set[str] = set()

    def submit(
        self,
        pid: str,
        smiles: str,
        toggles: dict[str, int],
        charge_method: str = "GASTEIGER",
    ) -> str:
        global _MOCK_JOB_COUNTER
        _MOCK_JOB_COUNTER += 1
        job_id = str(900000 + _MOCK_JOB_COUNTER)
        self._submitted_jobs[job_id] = pid
        # Finish at once
        self._completed_jobs.add(job_id)
        logger.info(
            "[mock] Submitted job %s for PID=%s (toggles=%s, charge=%s)",
            job_id,
            pid,
            toggles,
            charge_method,
        )
        return job_id

    def poll_status(
        self, job_id: str
    ) -> Literal["queued", "running", "completed", "failed"]:
        if job_id in self._completed_jobs:
            return "completed"
        if job_id in self._submitted_jobs:
            # Finish after the first check
            self._completed_jobs.add(job_id)
            return "running"
        return "failed"

    def get_results(
        self, pid: str, properties: list[PropertyType]
    ) -> dict[str, ComputedProperty]:
        results: dict[str, ComputedProperty] = {}
        # Random numbers seeded by the polymer ID
        pid_seed = hash(pid) % 10000
        rng = random.Random(pid_seed)

        for prop in properties:
            base = _MOCK_PROPERTY_VALUES.get(prop)
            if base is None:
                results[prop.value] = ComputedProperty(
                    property_type=prop,
                    value=None,
                    quality_note="[mock] Property not available",
                )
                continue

            base_val, base_std, unit = base
            # Add noise
            noise_frac = rng.gauss(0, 0.05)
            value = base_val * (1.0 + noise_frac)
            std = base_std * rng.uniform(0.8, 1.2)

            results[prop.value] = ComputedProperty(
                property_type=prop,
                value=round(value, 4),
                std=round(std, 4),
                unit=unit,
                source_file=PROPERTY_TO_RESULT_FILE.get(prop, ""),
                quality_note="[mock] Synthetic result for testing",
            )

        return results

    def get_error_log(self, pid: str, job_id: str) -> str:
        return f"[mock] No errors for job_id={job_id}, pid={pid}"
