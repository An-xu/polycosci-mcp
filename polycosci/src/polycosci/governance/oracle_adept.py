"""Oracle that runs ADEPT: submits a candidate, waits for the job, and reads the results."""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Callable, Iterable

from polycosci.schemas.messages import (
    PROPERTY_TO_ADEPT_TOGGLE,
    PropertyType,
    adept_toggle_dict,
)

from . import submission_chokepoint
from .contracts import (
    CandidateRecord,
    ClaimSpec,
    ExecutionProvenanceRecord,
    HashedArtifact,
    StageArtifact,
    StageName,
    StageStatus,
)
from .ledger import canonical_hash
from .provenance import record_execution_provenance
from .submission_ledger import SubmissionLedger, is_valid_job_id, submission_key

logger = logging.getLogger(__name__)

# Property names of a ClaimSpec and the ADEPT properties that measure them
CLAIM_TO_TYPE: dict[str, PropertyType] = {
    "kappa": PropertyType.TC,
    "tc": PropertyType.TC,
    "thermal_conductivity": PropertyType.TC,
    "tg": PropertyType.TG,
    "glass_transition": PropertyType.TG,
    "density": PropertyType.DENSITY,
    "rho": PropertyType.DENSITY,
    "rg": PropertyType.RG,
    "cp": PropertyType.CP,
    "dc": PropertyType.DC,
    "ri": PropertyType.RI,
    "visc": PropertyType.VISC,
    "bulk_modulus": PropertyType.BULK_MOD,
    "shear_modulus": PropertyType.SHEAR_MOD,
    "young_modulus": PropertyType.YOUNG_MOD,
    "homo": PropertyType.HOMO,
    "lumo": PropertyType.LUMO,
    "bandgap": PropertyType.BANDGAP,
}

_CLAIM_TO_TYPE = CLAIM_TO_TYPE

# Final job states
_TERMINAL_STATES = frozenset({"completed", "failed"})

# The cluster could not be reached
_PROBE_ERROR = "probe_error"

# The limit of new submissions is reached
_NO_RETRY = object()

# Log lines that show a failed build of the amorphous cell
_APG_FATAL_MARKERS: tuple[str, ...] = (
    "[fatal] apg failed",
    "cannot proceed without amorphous polymer structure",
    "apg failed",
)

# Log lines that show a failed equilibration
_OPT_FATAL_MARKERS: tuple[str, ...] = (
    "[fatal] eq1 failed",
    "[fatal] eq2 failed",
    "eq1 failed",
    "eq2 failed",
)


def _short_hash(*parts: object) -> str:
    """Hash that identifies an artifact."""
    payload = "|".join(str(p) for p in parts)
    return "fp-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _submission_key(h: str, toggles: dict[str, int]) -> str:
    """Key of a submission: the candidate and the stages to run."""
    return submission_key(h, toggles)


def _sanitize_pid(candidate: CandidateRecord) -> str:
    """Cluster-safe ID of a candidate."""
    stem = "".join(ch if ch.isalnum() else "_" for ch in (candidate.candidate_hash or ""))
    return f"cand_{stem}"[:48] or "cand_unknown"


class ADEPTOracle:
    """Runs candidates through ADEPT."""

    def __init__(
        self,
        *,
        wrapper: Any,
        charge_method: str = "GASTEIGER",
        poll_interval_seconds: float = 60.0,
        max_polls: int = 2880,  # 48 h at 60 s
        sleep: Callable[[float], None] = time.sleep,
        max_resubmit_attempts: int = 3,
        submission_ledger: SubmissionLedger | None = None,
        admission: Callable[[CandidateRecord], Any] | None = None,
    ) -> None:
        self._wrapper = wrapper
        self._admission = admission
        self._charge_method = charge_method
        self._poll_interval = poll_interval_seconds
        self._max_polls = max_polls
        self._sleep = sleep
        # One first submission plus the retries
        self._max_resubmit_attempts = max(0, int(max_resubmit_attempts))
        # Job ID of each submission
        self._submitted: dict[str, str] = {}
        # Number of real submissions of each key
        self._genuine_submits: dict[str, int] = {}
        # Ledger that keeps the job IDs after a restart
        self._submission_ledger = submission_ledger
        # How each candidate was really run
        self._exec_provenance: dict[str, ExecutionProvenanceRecord] = {}

    @property
    def max_resubmit_attempts(self) -> int:
        """Largest number of submissions per candidate."""
        return self._max_resubmit_attempts

    def bind_admission(self, admission: Callable[[CandidateRecord], Any]) -> None:
        """Set the check that runs before every submission."""
        if self._admission is not None and admission is not self._admission:
            raise ValueError(
                "an admission gate is already bound to this oracle — refusing to swap it"
            )
        self._admission = admission

    def execution_provenance(
        self, candidate_hash: str
    ) -> ExecutionProvenanceRecord | None:
        """How a candidate was really run, or ``None``."""
        return self._exec_provenance.get(candidate_hash)

    def _realized_charge_method(self, pid: str, job_id: str) -> str | None:
        """The charge method that the run really used, if it is known."""
        probe = getattr(self._wrapper, "get_realized_charge_method", None)
        if not callable(probe):
            return None
        try:
            realized = probe(pid, job_id)
        except Exception:  # noqa: BLE001
            logger.warning("get_realized_charge_method probe failed for job %s", job_id)
            return None
        return realized if isinstance(realized, str) and realized else None

    def _record_exec_provenance(
        self,
        h: str,
        pid: str,
        job_id: str,
        *,
        raw_log_hash: str,
        parsed_output_hash: str,
    ) -> None:
        """Store how a candidate was really run."""
        self._exec_provenance[h] = record_execution_provenance(
            candidate_hash=h,
            run_id=f"crc:{job_id}",
            requested_charge_method=self._charge_method,
            realized_charge_method=self._realized_charge_method(pid, job_id),
            # Versions that ADEPT does not report
            force_field_version="unreported",
            lammps_version="unreported",
            apg_version="unreported",
            seed=0,  # 0 = no seed recorded
            raw_log_hash=raw_log_hash,
            parsed_output_hash=parsed_output_hash,
        )

    @property
    def submission_ledger(self) -> SubmissionLedger | None:
        """The ledger of submitted jobs, or ``None``."""
        return self._submission_ledger

    # ------------------------------------------------------------------ #
    #  Oracle Protocol
    # ------------------------------------------------------------------ #
    def run(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact]:
        """Submit one candidate, wait for it, and return its stage results."""
        h = candidate.candidate_hash

        # Submit the job
        job_id, infra = self._ensure_submitted(candidate, claim_spec)
        if infra is not None:
            return infra

        # Wait until it ends
        name_to_type = self._requested_properties(claim_spec)
        proptypes = _ordered_unique(name_to_type.values())
        pid = _sanitize_pid(candidate)
        mandatory = self._mandatory_proptypes(claim_spec, name_to_type, proptypes)
        state = self._wait_for_terminal(job_id, pid, mandatory)

        # Read the results
        return self._stages_for_state(
            state, h, pid, job_id, claim_spec, name_to_type, proptypes,
            non_terminal_label="poll_exhausted",
        )

    def collect_once(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact] | None:
        """Check one candidate once, without waiting."""
        h = candidate.candidate_hash
        job_id, infra = self._ensure_submitted(candidate, claim_spec)
        if infra is not None:
            return infra
        name_to_type = self._requested_properties(claim_spec)
        proptypes = _ordered_unique(name_to_type.values())
        pid = _sanitize_pid(candidate)
        mandatory = self._mandatory_proptypes(claim_spec, name_to_type, proptypes)
        state = self._poll_once(job_id, pid, mandatory)
        if state not in _TERMINAL_STATES and state != _PROBE_ERROR:
            return None
        # Submit a failed candidate again, if allowed
        if state == "failed":
            retry = self._maybe_retry_failed(candidate, claim_spec)
            if retry is not _NO_RETRY:
                return retry  # type: ignore[return-value]
        return self._stages_for_state(
            state, h, pid, job_id, claim_spec, name_to_type, proptypes,
            non_terminal_label="poll_unreachable",
        )

    def _maybe_retry_failed(
        self, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> list[StageArtifact] | None | object:
        """Submit a failed candidate again if the limit is not reached."""
        sub_key = self._submission_key_for(candidate, claim_spec)
        # The limit is reached
        if self._genuine_submits.get(sub_key, 0) >= self._max_resubmit_attempts:
            logger.info(
                "ADEPT candidate %s: terminal MD failure at the resubmit cap (%d genuine "
                "attempts) — recording it as a terminal failure (no further retry).",
                candidate.candidate_id,
                self._genuine_submits.get(sub_key, 0),
            )
            return _NO_RETRY
        # Forget the failed job
        prior_attempts = self._genuine_submits.get(sub_key, 0)
        dead_job = self._submitted.pop(sub_key, None)
        if self._submission_ledger is not None:
            try:
                self._submission_ledger.delete(sub_key)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "ADEPT candidate %s: failed to evict dead job %s from the submission "
                    "ledger before retry; proceeding (the next submit re-derives the key).",
                    candidate.candidate_id, dead_job,
                )
        logger.warning(
            "ADEPT candidate %s: terminal MD failure on attempt %d (job %s) — AUTO-RE-SUBMITTING "
            "a fresh qsub (fresh pysimm pack) under the resubmit cap of %d.",
            candidate.candidate_id, prior_attempts, dead_job, self._max_resubmit_attempts,
        )
        # Submit again
        _job_id, infra = self._ensure_submitted(candidate, claim_spec)
        if infra is not None:
            return infra
        return None

    def _submission_key_for(self, candidate: CandidateRecord, claim_spec: ClaimSpec) -> str:
        """The submission key of a candidate and claim."""
        name_to_type = self._requested_properties(claim_spec)
        proptypes = _ordered_unique(name_to_type.values())
        measurable = [pt for pt in proptypes if pt in PROPERTY_TO_ADEPT_TOGGLE]
        toggles = adept_toggle_dict(measurable)
        return _submission_key(candidate.candidate_hash, toggles)

    def _mandatory_proptypes(
        self,
        claim_spec: ClaimSpec,
        name_to_type: dict[str, PropertyType],
        proptypes: list[PropertyType],
    ) -> list[PropertyType]:
        """The properties that must be finished: the primary one and every additional threshold."""
        primary_type = name_to_type.get(claim_spec.property)
        threshold_types = [
            name_to_type[t.property]
            for t in claim_spec.additional_thresholds
            if t.property in name_to_type
        ]
        mandatory = _ordered_unique(
            [pt for pt in [primary_type, *threshold_types] if pt is not None]
        )
        return mandatory or proptypes

    def _stages_for_state(
        self,
        state: str,
        h: str,
        pid: str,
        job_id: str,
        claim_spec: ClaimSpec,
        name_to_type: dict[str, PropertyType],
        proptypes: list[PropertyType],
        *,
        non_terminal_label: str,
    ) -> list[StageArtifact]:
        """Turn a job state into the list of stage results."""
        # The cluster could not be reached
        if state == _PROBE_ERROR:
            return self._infra_failure(h, "poll_unreachable")
        # The job failed
        if state == "failed":
            return self._failed_stages(h, pid, job_id)
        # The job did not finish in time
        if state != "completed":
            return self._infra_failure(h, f"{non_terminal_label}_{state}")
        # The job finished: read the results
        try:
            return self._completed_stages(
                h, pid, job_id, claim_spec, name_to_type, proptypes
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("ADEPT get_results failed for job %s", job_id)
            return self._infra_failure(h, "results_unreadable", exc)

    def _ensure_submitted(
        self, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> tuple[str | None, list[StageArtifact] | None]:
        """Submit one candidate once and return ``(job_id, None)``, or ``(None, stages)`` when it
        failed.
        """
        h = candidate.candidate_hash
        name_to_type = self._requested_properties(claim_spec)
        proptypes = _ordered_unique(name_to_type.values())
        measurable = [pt for pt in proptypes if pt in PROPERTY_TO_ADEPT_TOGGLE]
        toggles = adept_toggle_dict(measurable)
        pid = _sanitize_pid(candidate)
        sub_key = _submission_key(h, toggles)
        job_id = self._submitted.get(sub_key)
        if job_id is None and self._submission_ledger is not None:
            job_id = self._submission_ledger.get(sub_key)
            if job_id is not None:
                # Use the job that the ledger already has
                try:
                    persisted = self._submission_ledger.genuine_submits(sub_key)
                except Exception:  # noqa: BLE001
                    persisted = 0
                if persisted > self._genuine_submits.get(sub_key, 0):
                    self._genuine_submits[sub_key] = persisted
                self._submitted[sub_key] = job_id
        if job_id is None:
            # Stop at the limit of submissions
            if self._genuine_submits.get(sub_key, 0) >= self._max_resubmit_attempts:
                logger.error(
                    "ADEPT submit refused for candidate %s: genuine resubmit cap "
                    "(%d) reached for this submission key — refusing a %dth qsub "
                    "(guard against duplicate MD submission).",
                    candidate.candidate_id,
                    self._max_resubmit_attempts,
                    self._genuine_submits.get(sub_key, 0) + 1,
                )
                return None, self._infra_failure(h, "resubmit_cap_exceeded")
            # Submit the job
            try:
                job_id = submission_chokepoint.execute_real_submit(
                    qsub=lambda: self._wrapper.submit(
                        pid, candidate.smiles, toggles, charge_method=self._charge_method
                    ),
                    candidate=candidate,
                    admission=self._admission,
                )
            except submission_chokepoint.SubmissionChokepointRefused as exc:
                # The check refused the candidate
                logger.error(
                    "ADEPT submit refused for candidate %s: not APG-admissible (%s)",
                    candidate.candidate_id, exc.reason,
                )
                return None, self._infra_failure(h, "admission_refused", exc)
            except submission_chokepoint.SubmissionChokepointInvalidJobId:
                # Nothing was queued: count the attempt
                self._genuine_submits[sub_key] = self._genuine_submits.get(sub_key, 0) + 1
                logger.error(
                    "ADEPT submit returned a non-job-id for candidate %s",
                    candidate.candidate_id,
                )
                return None, self._infra_failure(h, "invalid_job_id")
            except Exception as exc:  # noqa: BLE001
                logger.exception("ADEPT submit failed for candidate %s", candidate.candidate_id)
                return None, self._infra_failure(h, "submit_failed", exc)
            # Count the submission
            self._genuine_submits[sub_key] = self._genuine_submits.get(sub_key, 0) + 1
            self._submitted[sub_key] = job_id
            if self._submission_ledger is not None:
                from .adept_primitives import _executor_run_pid

                self._submission_ledger.put(
                    sub_key, job_id, run_pid=_executor_run_pid(self._wrapper, job_id)
                )
                # Save the count in the ledger
                try:
                    self._submission_ledger.set_genuine_submits(
                        sub_key, self._genuine_submits[sub_key]
                    )
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "ADEPT candidate %s: failed to persist the genuine-submit count to the "
                        "submission ledger; the cap still holds in-process this run.",
                        candidate.candidate_id,
                    )
        return job_id, None

    def submit_all(
        self, *, candidates: Iterable[CandidateRecord], claim_spec: ClaimSpec
    ) -> None:
        """Submit every candidate so that the jobs run at the same time."""
        for candidate in candidates:
            try:
                self._ensure_submitted(candidate, claim_spec)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "batch pre-submit failed for candidate %s; run() will re-attempt/attribute",
                    getattr(candidate, "candidate_id", "?"),
                )

    def has_confirmed_submission(
        self, *, candidate: CandidateRecord, claim_spec: ClaimSpec
    ) -> bool:
        """True if the candidate has a job ID."""
        try:
            sub_key = self._submission_key_for(candidate, claim_spec)
        except Exception:  # noqa: BLE001
            return False
        job_id = self._submitted.get(sub_key)
        if job_id is None and self._submission_ledger is not None:
            try:
                job_id = self._submission_ledger.get(sub_key)
            except Exception:  # noqa: BLE001
                return False
        return job_id is not None and is_valid_job_id(job_id)

    @classmethod
    def from_config(cls, config: dict, **kwargs: Any) -> "ADEPTOracle":
        """Build the oracle from the ``adept`` block of the config."""
        from polycosci.tools.adept_wrapper import ADEPTWrapper

        adept_cfg = config.get("adept", config)
        wrapper = ADEPTWrapper(adept_cfg)
        poll_interval = adept_cfg.get("poll_interval_seconds", 60.0)
        # Waiting time: ``max_poll_hours``
        max_poll_hours = adept_cfg.get("max_poll_hours", 48)
        kwargs.setdefault(
            "max_polls",
            max(1, int(float(max_poll_hours) * 3600.0 / max(1.0, float(poll_interval)))),
        )
        kwargs.setdefault(
            "max_resubmit_attempts", int(adept_cfg.get("max_resubmit_attempts", 3))
        )
        return cls(
            wrapper=wrapper,
            charge_method=adept_cfg.get("charge_method", "GASTEIGER"),
            poll_interval_seconds=poll_interval,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    #  Internals
    # ------------------------------------------------------------------ #
    def _requested_properties(self, claim_spec: ClaimSpec) -> dict[str, PropertyType]:
        """Names and ADEPT properties of everything the claim needs."""
        names: list[str] = [claim_spec.property]
        names.extend(w.property for w in claim_spec.constraints)
        names.extend(t.property for t in claim_spec.additional_thresholds)
        out: dict[str, PropertyType] = {}
        for name in names:
            key = (name or "").strip().lower()
            pt = _CLAIM_TO_TYPE.get(key)
            if pt is None:
                logger.warning(
                    "ClaimSpec property %r has no ADEPT PropertyType mapping; "
                    "it will not be measured.",
                    name,
                )
                continue
            out[name] = pt
        return out

    def _wait_for_terminal(
        self, job_id: str, pid: str, proptypes: list[PropertyType]
    ) -> str:
        """Check the job until it ends or the time is up."""
        last = "queued"
        for _ in range(max(1, self._max_polls)):
            last = self._poll_once(job_id, pid, proptypes)
            if last in _TERMINAL_STATES:
                return last
            if self._poll_interval:
                self._sleep(self._poll_interval)
        if last == _PROBE_ERROR:
            logger.warning("ADEPT job %s: poll never reached the cluster (infra)", job_id)
            return _PROBE_ERROR
        logger.warning("ADEPT job %s did not reach a terminal state in %d polls", job_id, self._max_polls)
        return last

    def _poll_once(self, job_id: str, pid: str, proptypes: list[PropertyType]) -> str:
        """Check the job state once."""
        try:
            try:
                return self._wrapper.poll_status(
                    job_id, pid, required_properties=proptypes
                )
            except TypeError:
                return self._wrapper.poll_status(job_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("poll_status probe failed for job %s: %s", job_id, exc)
            return _PROBE_ERROR

    def _infra_failure(
        self, h: str, reason: str, exc: object | None = None
    ) -> list[StageArtifact]:
        """Stage result for a failure outside the simulation."""
        detail = type(exc).__name__ if exc is not None else ""
        label = f"infra_{reason}" + (f": {detail}" if detail else "")
        return [
            StageArtifact(
                candidate_hash=h,
                stage=StageName.APG,
                status=StageStatus.FAILED,
                failure_label=label,
                artifacts=[
                    HashedArtifact(name="infra.error", hash=_short_hash(h, reason, detail))
                ],
            )
        ]

    def _failed_stages(self, h: str, pid: str, job_id: str) -> list[StageArtifact]:
        """Stage results of a failed job; the log shows which stage failed."""
        log_available = True
        try:
            log = self._wrapper.get_error_log(pid, job_id) or ""
        except Exception:  # noqa: BLE001
            logger.exception("get_error_log failed for job %s", job_id)
            log = ""
            log_available = False
        log_lc = log.lower()
        if log_available:
            log_name = "nemd.log"
            log_hash = _short_hash(h, "errlog", log[:512])
        else:
            log_name = "errlog.unavailable"
            log_hash = _short_hash(h, "errlog-unavailable")

        # Store how the run was done
        self._record_exec_provenance(
            h, pid, job_id,
            raw_log_hash=(
                "sha256:" + hashlib.sha256(log.encode("utf-8")).hexdigest()
                if log_available
                else "unavailable:error-log-unreadable"
            ),
            parsed_output_hash="unavailable:no-parsed-output",
        )

        if any(marker in log_lc for marker in _APG_FATAL_MARKERS):
            # The cell could not be built
            return [
                StageArtifact(
                    candidate_hash=h,
                    stage=StageName.APG,
                    status=StageStatus.FAILED,
                    failure_label="apg_failed",
                    artifacts=[HashedArtifact(name="apg.log", hash=log_hash)],
                )
            ]
        if any(marker in log_lc for marker in _OPT_FATAL_MARKERS):
            # The equilibration failed
            return [
                _build_ok(h, StageName.APG),
                StageArtifact(
                    candidate_hash=h,
                    stage=StageName.OPT,
                    status=StageStatus.FAILED,
                    failure_label="opt_failed",
                    artifacts=[HashedArtifact(name="opt.log", hash=log_hash)],
                ),
            ]
        # The property run failed
        return [
            _build_ok(h, StageName.APG),
            _build_ok(h, StageName.OPT),
            StageArtifact(
                candidate_hash=h,
                stage=StageName.FULL_VERIFIER,
                status=StageStatus.FAILED,
                failure_label="verifier_failed",
                artifacts=[HashedArtifact(name=log_name, hash=log_hash)],
            ),
        ]

    def _completed_stages(
        self,
        h: str,
        pid: str,
        job_id: str,
        claim_spec: ClaimSpec,
        name_to_type: dict[str, PropertyType],
        proptypes: list[PropertyType],
    ) -> list[StageArtifact]:
        """Read the results of a finished job."""
        results = self._wrapper.get_results(pid, proptypes, job_id=job_id)

        primary_type = name_to_type.get(claim_spec.property)
        primary = results.get(primary_type.value) if primary_type else None
        primary_value = getattr(primary, "value", None) if primary else None

        build = [_build_ok(h, StageName.APG), _build_ok(h, StageName.OPT)]

        if primary_value is None:
            # No value for the primary property
            self._record_exec_provenance(
                h, pid, job_id,
                raw_log_hash="unavailable:raw-log-not-fetched",
                parsed_output_hash="unavailable:no-primary-value",
            )
            missing_name = f"{claim_spec.property}.missing"
            return build + [
                StageArtifact(
                    candidate_hash=h,
                    stage=StageName.FULL_VERIFIER,
                    status=StageStatus.FAILED,
                    failure_label="no_primary_value",
                    artifacts=[
                        HashedArtifact(
                            name=missing_name,
                            hash=_short_hash(h, f"no-{claim_spec.property}"),
                        )
                    ],
                )
            ]

        # Use the property names of the claim
        values: dict[str, float] = {}
        for claim_name, pt in name_to_type.items():
            cp = results.get(pt.value)
            val = getattr(cp, "value", None) if cp else None
            if val is not None:
                values[claim_name] = float(val)

        value_stats: dict[str, float] = {}
        primary_std = getattr(primary, "std", None)
        if primary_std is not None and primary_value:
            value_stats[f"{claim_spec.property}_rel_std"] = float(primary_std) / float(primary_value)

        # Store how the run was done
        self._record_exec_provenance(
            h, pid, job_id,
            raw_log_hash="unavailable:raw-log-not-fetched",
            parsed_output_hash=canonical_hash(
                {"candidate": h, "values": values, "value_stats": value_stats}
            ),
        )

        src_file = getattr(primary, "source_file", "") or f"{claim_spec.property}.csv"
        verifier = StageArtifact(
            candidate_hash=h,
            stage=StageName.FULL_VERIFIER,
            status=StageStatus.SUCCESS,
            artifacts=[HashedArtifact(name=src_file, hash=_short_hash(h, src_file, primary_value))],
            values=values,
            value_stats=value_stats,
        )
        return build + [verifier]


def _build_ok(h: str, stage: StageName) -> StageArtifact:
    """Stage result of a finished build stage."""
    return StageArtifact(
        candidate_hash=h,
        stage=stage,
        status=StageStatus.SUCCESS,
        artifacts=[
            HashedArtifact(
                name=f"{stage.value.lower()}.data.unverified-remote",
                hash=_short_hash(h, stage.value),
            )
        ],
    )


def _ordered_unique(items: Iterable[PropertyType]) -> list[PropertyType]:
    """Remove duplicates and keep the order."""
    seen: set[PropertyType] = set()
    out: list[PropertyType] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
