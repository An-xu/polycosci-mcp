"""Raw ADEPT measurements: submit, check, and collect."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from polycosci.schemas.messages import (
    ComputedProperty,
    PROPERTY_TO_ADEPT_TOGGLE,
    PROPERTY_TO_RESULT_FILE,
    PropertyType,
    adept_toggle_dict,
    apg_stage_runs,
    dft_stage_runs,
    property_method,
)

from . import submission_chokepoint
from .admission import AdmissionVerdict
from .contracts import CandidateRecord
from .ledger import canonical_hash
from .submission_ledger import SubmissionLedger, raw_submission_key


AdeptSubmissionFailureReason = Literal[
    "authorization_refused",
    "admission_refused",
    "grant_not_approved",
    "grant_expired",
    "eligible_set_mismatch",
    "candidate_not_eligible",
    "grant_budget_unavailable",
    "grant_budget_exhausted",
    "property_outside_measurement_scope",
    "invalid_job_id",
    "submit_failed",
]

AdeptPropertyAvailabilityStatus = Literal["live", "unavailable"]

_SUBMISSION_FAILURE_MESSAGES: dict[AdeptSubmissionFailureReason, str] = {
    "authorization_refused": "raw ADEPT submit was refused by server policy",
    "admission_refused": (
        "candidate(s) failed the pre-MD admission gate for the stages THIS batch "
        "runs (property-aware: the pysimm/APG typability check when a cell is "
        "built, the RDKit embed preflight when a DFT stage runs) — remove the "
        "offending candidates and resubmit; a different property set may admit them"
    ),
    "grant_not_approved": "loop grant is not approved",
    "grant_expired": "loop grant is expired or not yet active",
    "eligible_set_mismatch": "runtime eligible set does not match the grant",
    "candidate_not_eligible": "candidate is not in the grant eligible set",
    "grant_budget_unavailable": "persistent grant budget ledger is required",
    "grant_budget_exhausted": "grant budget is exhausted",
    "property_outside_measurement_scope": "requested property is outside the raw measurement policy scope",
    "invalid_job_id": "ADEPT executor did not return a valid job id",
    "submit_failed": "ADEPT executor submit failed",
}

# Properties that ADEPT can measure
_LIVE_RAW_ADEPT_PROPERTIES: frozenset[PropertyType] = frozenset(
    {
        PropertyType.TC,
        PropertyType.DENSITY,
        PropertyType.RG,
        PropertyType.HOMO,
        PropertyType.LUMO,
        PropertyType.BANDGAP,
        PropertyType.TG,
        PropertyType.VISC,
        PropertyType.CP,
        PropertyType.DC,
        PropertyType.RI,
        PropertyType.BULK_MOD,
        PropertyType.SHEAR_MOD,
        PropertyType.YOUNG_MOD,
    }
)

_LIVE_PROPERTY_NOTES: dict[PropertyType, str] = {
    PropertyType.TC: "Computed with MD; TC_MD.csv carries job/run provenance.",
    PropertyType.DENSITY: "Computed with MD; RHO_MD.csv carries job/run provenance.",
    PropertyType.RG: "Computed with MD; RG_MD.csv carries job/run provenance.",
    PropertyType.HOMO: "Computed with DFT; HOMO_DFT.csv carries job/run provenance.",
    PropertyType.LUMO: "Computed with DFT; LUMO_DFT.csv carries job/run provenance.",
    PropertyType.BANDGAP: "Computed with DFT; BANDGAP_DFT.csv carries job/run provenance.",
    PropertyType.TG: (
        "Computed with MD; TG_MD.csv carries job/run provenance. MD-measured Tg — the "
        "LAMMPS ramp is seeded by predict_tg.py (MLP over SMILES, model_mlp_tg.pkl), "
        "so novel candidates run with NO experimental-data gate."
    ),
    PropertyType.VISC: (
        "Computed with MD; VISC_MD.csv carries job/run provenance. Simulation "
        "temperature is seeded by predict_tg.py's MLP Tg (no experimental gate)."
    ),
    PropertyType.CP: (
        "Computed with MD (DO_EMD); CP_MD.csv carries job/run provenance. "
        "NOTE: classical-MD heat capacity runs systematically HIGH "
        "— treat as relative/ranking signal, not absolute."
    ),
    PropertyType.DC: (
        "Computed with MD and DFT (DO_DC, after the DFT stage); DC_MD.csv "
        "carries job/run provenance. Validation in a full run is still pending."
    ),
    PropertyType.RI: (
        "Computed with MD and DFT (DO_DC family); RI_MD.csv carries job/run provenance. "
        "Validation in a full run is still pending."
    ),
    PropertyType.BULK_MOD: (
        "Computed with MD (DO_EMD, single-NPT modulus set); "
        "K_MD.csv carries job/run provenance."
    ),
    PropertyType.SHEAR_MOD: (
        "Computed with MD (DO_EMD); "
        "G_MD.csv carries job/run provenance."
    ),
    PropertyType.YOUNG_MOD: (
        "Computed with MD (DO_EMD); "
        "E_MD.csv carries job/run provenance."
    ),
}

_GATED_PROPERTY_NOTES: dict[PropertyType, str] = {}

_UNAVAILABLE_PROPERTY_NOTE = (
    "ADEPT has a schema/toggle placeholder for this property, but this server cannot yet "
    "read its result together with the job and run it came from."
)


class AdeptSubmissionRefused(RuntimeError):
    """A raw measurement was refused."""

    def __init__(
        self, reason: AdeptSubmissionFailureReason, detail: str | None = None
    ) -> None:
        self.reason = reason
        super().__init__(detail if detail is not None else reason)


class AdeptMethod(str, Enum):
    """How ADEPT computes a property."""

    AUTO = "auto"
    MD = "md"
    DFT = "dft"


class AdeptPropertyRequest(BaseModel):
    """One property to measure."""

    model_config = ConfigDict(extra="forbid")

    property: PropertyType
    method: AdeptMethod = AdeptMethod.AUTO


class AdeptExecutionOptions(BaseModel):
    """Options of a measurement."""

    model_config = ConfigDict(extra="forbid")

    charge_method: Literal["RESP", "GASTEIGER"] = "GASTEIGER"
    max_submissions: int | None = Field(default=None, ge=1)


class AdeptMeasurementRequest(BaseModel):
    """Request to measure some properties of some candidates."""

    model_config = ConfigDict(extra="forbid")

    candidate_records: list[CandidateRecord] = Field(min_length=1)
    property_requests: list[AdeptPropertyRequest] = Field(min_length=1)
    execution_options: AdeptExecutionOptions = Field(
        default_factory=AdeptExecutionOptions
    )


class AdeptPropertyCapability(BaseModel):
    """One property that ADEPT can measure."""

    property: PropertyType
    method: AdeptMethod
    toggle: str
    result_file: str | None = None
    available: bool
    availability: AdeptPropertyAvailabilityStatus
    availability_note: str
    # Whether this server can measure it
    available_in_this_mode: bool = True


class AdeptCapabilities(BaseModel):
    """The properties and methods of ADEPT."""

    methods: list[AdeptMethod]
    properties: list[AdeptPropertyCapability]
    is_certificate: Literal[False] = False
    # Whether this server offers raw measurements
    raw_lane_available: bool = True
    note: str = (
        "ADEPT primitives return raw measurements and job provenance only; "
        "they are not certificates."
    )


class ResolvedAdeptProperty(BaseModel):
    """A property with its method, stage, and result file."""

    property: PropertyType
    method: AdeptMethod
    toggle: str
    result_file: str | None = None


class AdeptMeasurementJob(BaseModel):
    """One submitted job."""

    batch_id: str
    pid: str
    run_pid: str | None = None
    job_id: str
    candidate_id: str
    candidate_hash: str
    canonical_key: str
    canonical_smiles: str
    properties: list[ResolvedAdeptProperty]
    charge_method: Literal["RESP", "GASTEIGER"]
    ledger_status: Literal[
        "not_configured",
        "reused_cache",
        "reused_ledger",
        "recorded",
        "write_failed",
    ] = "not_configured"
    status: Literal["submitted", "queued", "running", "completed", "failed"] = (
        "submitted"
    )


class AdeptSubmissionFailure(BaseModel):
    """One candidate without a job."""

    candidate_id: str
    candidate_hash: str
    canonical_smiles: str
    reason: AdeptSubmissionFailureReason
    message: str


class AdeptMeasurementBatch(BaseModel):
    """The submitted jobs of a request."""

    batch_id: str
    batch_status: Literal["submitted", "partial_failure", "failed"] = "submitted"
    jobs: list[AdeptMeasurementJob]
    n_submitted: int
    submission_failures: list[AdeptSubmissionFailure] = Field(default_factory=list)
    n_submission_failed: int = 0
    n_unattempted: int = 0
    partial_failure: bool = False
    # The ADEPT switches of the jobs, 0 or 1
    stage_toggles: dict[str, int] = Field(default_factory=dict)
    is_certificate: Literal[False] = False
    lane_ledger_status: Literal[
        "not_configured",
        "no_submitted_jobs",
        "recorded",
        "write_failed",
    ] = "not_configured"
    note: str = (
        "Submitted for raw ADEPT measurement. Use the governed certification "
        "layer separately for ClaimSpec adjudication."
    )


class AdeptJobStatus(BaseModel):
    """State of one job."""

    pid: str
    run_pid: str | None = None
    job_id: str
    candidate_hash: str
    status: Literal["submitted", "queued", "running", "completed", "failed"]
    is_certificate: Literal[False] = False


class AdeptMeasurementStatus(BaseModel):
    """State of all jobs of a batch."""

    batch_id: str
    jobs: list[AdeptJobStatus]
    terminal: bool
    is_certificate: Literal[False] = False


class AdeptMeasurementEvidence(BaseModel):
    """Where a measured value comes from."""

    evidence_type: Literal["raw_adept_measurement"] = "raw_adept_measurement"
    method: AdeptMethod
    pid: str
    run_pid: str | None = None
    job_id: str
    result_file: str | None = None
    is_certificate: Literal[False] = False


class AdeptMeasurementValue(BaseModel):
    """One measured value."""

    candidate_id: str
    candidate_hash: str
    property: PropertyType
    method: AdeptMethod
    status: Literal["success", "missing", "failed", "running", "queued"]
    value: float | None = None
    std: float | None = None
    unit: str = ""
    quality_note: str | None = None
    evidence: AdeptMeasurementEvidence

    @field_validator("value", "std", mode="before")
    @classmethod
    def _finite_or_none(cls, value: object) -> object:
        if value is None:
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None


class AdeptMeasurementResults(BaseModel):
    """The measured values of a batch."""

    batch_id: str
    results: list[AdeptMeasurementValue]
    n_results: int
    n_missing: int
    n_failed: int
    is_certificate: Literal[False] = False
    note: str = (
        "Raw ADEPT measured property values. These are evidence inputs, not "
        "ClaimSpec certificates."
    )


class AdeptJobLog(BaseModel):
    """The log of one job."""

    pid: str
    job_id: str
    candidate_hash: str
    log_available: bool
    diagnostic: Literal["available_withheld", "unavailable"]
    is_certificate: Literal[False] = False
    note: str = (
        "Raw ADEPT logs are not returned here; they are in the ADEPT "
        "Log_Files folder on the cluster."
    )


class AdeptLogs(BaseModel):
    """The logs of a batch."""

    batch_id: str
    jobs: list[AdeptJobLog]
    is_certificate: Literal[False] = False


@runtime_checkable
class AdeptExecutor(Protocol):
    """The functions of ``ADEPTWrapper`` that are used here."""

    def submit(
        self,
        pid: str,
        smiles: str,
        toggles: dict[str, int],
        charge_method: str = "GASTEIGER",
    ) -> str: ...

    def poll_status(self, job_id: str, *args: Any, **kwargs: Any) -> str: ...

    def get_results(
        self, pid: str, properties: list[PropertyType], *args: Any, **kwargs: Any
    ) -> dict[str, ComputedProperty]: ...

    def get_error_log(self, pid: str, job_id: str) -> str: ...


AdeptSubmissionAuthorizer = Callable[
    [CandidateRecord, list[ResolvedAdeptProperty]], None
]
AdeptSubmissionReserver = Callable[[CandidateRecord, list[ResolvedAdeptProperty], str], None]
# Gives a job back to the budget
AdeptSubmissionRefunder = Callable[[CandidateRecord, list[ResolvedAdeptProperty], str], None]

# Checks a candidate before submission
AdeptSubmissionAdmission = Callable[[CandidateRecord, bool, bool], "AdmissionVerdict"]


def adept_capabilities(raw_lane_available: bool = True) -> AdeptCapabilities:
    """List the properties and methods of ADEPT."""

    properties = [
        _property_capability(prop, raw_lane_available=raw_lane_available)
        for prop in sorted(PropertyType, key=lambda p: p.value)
    ]
    return AdeptCapabilities(
        methods=[AdeptMethod.MD, AdeptMethod.DFT],
        properties=properties,
        raw_lane_available=raw_lane_available,
    )


def _property_capability(
    prop: PropertyType, *, raw_lane_available: bool = True
) -> AdeptPropertyCapability:
    """Describe one property."""

    method = AdeptMethod(property_method(prop).lower())
    available = prop in _LIVE_RAW_ADEPT_PROPERTIES
    return AdeptPropertyCapability(
        property=prop,
        method=method,
        toggle=PROPERTY_TO_ADEPT_TOGGLE[prop],
        result_file=PROPERTY_TO_RESULT_FILE.get(prop),
        available=available,
        availability="live" if available else "unavailable",
        availability_note=_LIVE_PROPERTY_NOTES.get(
            prop, _GATED_PROPERTY_NOTES.get(prop, _UNAVAILABLE_PROPERTY_NOTE)
        ),
        available_in_this_mode=available and raw_lane_available,
    )


def resolve_property_requests(
    requests: list[AdeptPropertyRequest],
) -> list[ResolvedAdeptProperty]:
    """Check the requested properties."""

    seen: set[PropertyType] = set()
    resolved: list[ResolvedAdeptProperty] = []
    for req in requests:
        prop = req.property
        native = AdeptMethod(property_method(prop).lower())
        if req.method is not AdeptMethod.AUTO and req.method is not native:
            raise ValueError(
                f"{prop.value} is an ADEPT {native.value.upper()} property, "
                f"not {req.method.value.upper()}"
            )
        capability = _property_capability(prop)
        if not capability.available:
            raise ValueError(
                f"{prop.value} is not currently available for raw ADEPT measurement: "
                f"{capability.availability_note}"
            )
        if prop in seen:
            continue
        seen.add(prop)
        resolved.append(
            ResolvedAdeptProperty(
                property=prop,
                method=native,
                toggle=PROPERTY_TO_ADEPT_TOGGLE[prop],
                result_file=PROPERTY_TO_RESULT_FILE.get(prop),
            )
        )
    return resolved


def submit_measurement_batch(
    executor: AdeptExecutor,
    request: AdeptMeasurementRequest,
    *,
    submission_authorizer: AdeptSubmissionAuthorizer | None = None,
    submission_reserver: AdeptSubmissionReserver | None = None,
    submission_refunder: AdeptSubmissionRefunder | None = None,
    submission_ledger: SubmissionLedger | None = None,
    submission_cache: dict[str, str] | None = None,
    submission_admission: AdeptSubmissionAdmission | None = None,
) -> AdeptMeasurementBatch:
    """Submit the jobs of a request."""

    if submission_ledger is not None and type(submission_ledger) is not SubmissionLedger:
        raise ValueError("submission_ledger must be an exact SubmissionLedger")

    properties = resolve_property_requests(request.property_requests)
    if not properties:
        raise ValueError("at least one property must be requested")

    candidates = _dedupe_and_validate_candidates(request.candidate_records)

    # Stages that the jobs will run
    selected = [p.property for p in properties]
    toggles = adept_toggle_dict(selected)
    charge_method = request.execution_options.charge_method
    run_apg = apg_stage_runs(toggles)
    run_dft = dft_stage_runs(toggles, charge_method)
    _admit = (
        (lambda candidate: submission_admission(candidate, run_apg, run_dft))
        if submission_admission is not None
        else None
    )

    # Check every candidate before any submission
    if _admit is not None:
        refused = [
            (candidate, verdict)
            for candidate in candidates
            if not (verdict := _admit(candidate)).admissible
        ]
        if refused:
            details = "; ".join(
                f"{candidate.candidate_hash}: {verdict.reason}"
                for candidate, verdict in refused
            )
            raise AdeptSubmissionRefused(
                "admission_refused",
                f"measurement request refused: {len(refused)} candidate(s) failed "
                f"pre-MD admission for the stages this batch runs — "
                f"{details}. Remove them and resubmit.",
            )
    max_submissions = request.execution_options.max_submissions
    if max_submissions is not None and len(candidates) > max_submissions:
        raise ValueError(
            f"measurement request has {len(candidates)} unique candidates, "
            f"exceeding max_submissions={max_submissions}"
        )

    batch_id = f"adept_{uuid.uuid4().hex[:12]}"
    jobs: list[AdeptMeasurementJob] = []
    submission_failures: list[AdeptSubmissionFailure] = []

    for candidate in candidates:
        pid = _measurement_pid(candidate)
        # Whether a job was taken from the budget
        reserved_slot = False
        ledger_status: Literal[
            "not_configured",
            "reused_cache",
            "reused_ledger",
            "recorded",
            "write_failed",
        ] = "not_configured"
        try:
            if submission_authorizer is not None:
                submission_authorizer(candidate, properties)
            sub_key = raw_submission_key(
                candidate.candidate_hash,
                toggles,
                charge_method=request.execution_options.charge_method,
            )
            run_pid: str | None = None
            job_id = submission_cache.get(sub_key) if submission_cache is not None else None
            if job_id is not None:
                ledger_status = "reused_cache"
                run_pid = _executor_run_pid(executor, job_id)
                if run_pid is None and _executor_missing_job_registry_entry(executor, job_id):
                    job_id = None
                    ledger_status = "not_configured"
            if job_id is None and submission_ledger is not None:
                raw_record = SubmissionLedger.get_raw_submission(submission_ledger, sub_key)
                if raw_record is not None:
                    ledger_job_id, ledger_run_pid = raw_record
                    run_pid = ledger_run_pid or _executor_run_pid(executor, ledger_job_id)
                    if run_pid is not None or not _executor_missing_job_registry_entry(
                        executor, ledger_job_id
                    ):
                        job_id = ledger_job_id
                        ledger_status = "reused_ledger"
            if job_id is None:
                # Submit the job
                try:
                    job_id = submission_chokepoint.execute_real_submit(
                        qsub=lambda: executor.submit(
                            pid,
                            candidate.canonical_smiles,
                            toggles,
                            request.execution_options.charge_method,
                        ),
                        candidate=candidate,
                        admission=_admit,
                        reserve=(
                            (lambda: submission_reserver(candidate, properties, sub_key))
                            if submission_reserver is not None
                            else None
                        ),
                        refund=(
                            (lambda: submission_refunder(candidate, properties, sub_key))
                            if submission_refunder is not None
                            else None
                        ),
                    )
                except submission_chokepoint.SubmissionChokepointInvalidJobId as exc:
                    raise AdeptSubmissionRefused("invalid_job_id") from exc
                except submission_chokepoint.SubmissionChokepointRefused as exc:
                    raise AdeptSubmissionRefused("admission_refused") from exc
                reserved_slot = True
                run_pid = _executor_run_pid(executor, job_id)
                if submission_ledger is not None:
                    try:
                        SubmissionLedger.put_raw_submission(
                            submission_ledger,
                            sub_key,
                            job_id,
                            run_pid=run_pid,
                        )
                        ledger_status = "recorded"
                    except Exception:  # noqa: BLE001
                        ledger_status = "write_failed"
                if submission_cache is not None:
                    submission_cache[sub_key] = job_id
        except Exception as exc:  # noqa: BLE001
            # Give the job back to the budget after an error
            if reserved_slot and submission_refunder is not None:
                try:
                    submission_refunder(candidate, properties, sub_key)
                except Exception:  # noqa: BLE001
                    pass
            submission_failures.append(
                _submission_failure_from_exception(candidate, exc)
            )
            break
        jobs.append(
            AdeptMeasurementJob(
                batch_id=batch_id,
                pid=pid,
                run_pid=run_pid,
                job_id=str(job_id),
                candidate_id=candidate.candidate_id,
                candidate_hash=candidate.candidate_hash,
                canonical_key=candidate_canonical_key(candidate),
                canonical_smiles=candidate.canonical_smiles,
                properties=properties,
                charge_method=request.execution_options.charge_method,
                ledger_status=ledger_status,
            )
        )

    n_failed = len(submission_failures)
    batch_status: Literal["submitted", "partial_failure", "failed"] = "submitted"
    if n_failed:
        batch_status = "partial_failure" if jobs else "failed"
    return AdeptMeasurementBatch(
        batch_id=batch_id,
        batch_status=batch_status,
        stage_toggles=dict(toggles),
        jobs=jobs,
        n_submitted=len(jobs),
        submission_failures=submission_failures,
        n_submission_failed=n_failed,
        n_unattempted=max(0, len(candidates) - len(jobs) - n_failed),
        partial_failure=bool(n_failed),
    )


def measurement_status(
    executor: AdeptExecutor,
    batch: AdeptMeasurementBatch,
) -> AdeptMeasurementStatus:
    """Check the state of every job."""

    statuses: list[AdeptJobStatus] = []
    for job in batch.jobs:
        status = _poll_status(executor, job)
        job.status = status
        statuses.append(
            AdeptJobStatus(
                pid=job.pid,
                run_pid=job.run_pid,
                job_id=job.job_id,
                candidate_hash=job.candidate_hash,
                status=status,
            )
        )
    terminal = all(s.status in ("completed", "failed") for s in statuses)
    return AdeptMeasurementStatus(
        batch_id=batch.batch_id,
        jobs=statuses,
        terminal=terminal,
    )


def collect_measurement_results(
    executor: AdeptExecutor,
    batch: AdeptMeasurementBatch,
) -> AdeptMeasurementResults:
    """Read the measured values."""

    results: list[AdeptMeasurementValue] = []
    n_missing = 0
    n_failed = 0
    for job in batch.jobs:
        status = _poll_status(executor, job)
        job.status = status
        if status in ("queued", "running", "submitted"):
            for prop in job.properties:
                n_missing += 1
                results.append(_value_from_missing(job, prop, status=status))
            continue
        if status == "failed":
            for prop in job.properties:
                n_failed += 1
                results.append(_value_from_missing(job, prop, status="failed"))
            continue

        raw = _get_results(executor, job)
        for prop in job.properties:
            computed = _computed_for(raw, prop.property)
            if computed is None or not _has_finite_value(computed):
                n_missing += 1
                results.append(_value_from_missing(job, prop, status="missing"))
                continue
            results.append(_value_from_computed(job, prop, computed))

    return AdeptMeasurementResults(
        batch_id=batch.batch_id,
        results=results,
        n_results=sum(1 for r in results if r.status == "success"),
        n_missing=n_missing,
        n_failed=n_failed,
    )


def measurement_logs(
    executor: AdeptExecutor,
    batch: AdeptMeasurementBatch,
    *,
    job_id: str | None = None,
) -> AdeptLogs:
    """Read the logs of all jobs or of one job."""

    selected = [job for job in batch.jobs if job_id is None or job.job_id == job_id]
    if job_id is not None and not selected:
        raise ValueError(f"unknown job_id {job_id!r} for batch {batch.batch_id!r}")
    return AdeptLogs(
        batch_id=batch.batch_id,
        jobs=[_bounded_log_probe(executor, job) for job in selected],
    )


def _submission_failure_from_exception(
    candidate: CandidateRecord,
    exc: Exception,
) -> AdeptSubmissionFailure:
    reason: AdeptSubmissionFailureReason
    if isinstance(exc, AdeptSubmissionRefused):
        reason = exc.reason
    elif isinstance(exc, PermissionError):
        reason = "authorization_refused"
    else:
        reason = "submit_failed"
    return AdeptSubmissionFailure(
        candidate_id=candidate.candidate_id,
        candidate_hash=candidate.candidate_hash,
        canonical_smiles=candidate.canonical_smiles,
        reason=reason,
        message=_SUBMISSION_FAILURE_MESSAGES[reason],
    )


def _bounded_log_probe(executor: AdeptExecutor, job: AdeptMeasurementJob) -> AdeptJobLog:
    try:
        text = executor.get_error_log(job.run_pid or job.pid, job.job_id)
        available = _log_text_available(text)
    except Exception:  # noqa: BLE001
        available = False
    return AdeptJobLog(
        pid=job.pid,
        job_id=job.job_id,
        candidate_hash=job.candidate_hash,
        log_available=available,
        diagnostic="available_withheld" if available else "unavailable",
    )


def _log_text_available(text: object) -> bool:
    if not isinstance(text, str):
        return False
    normalized = " ".join(text.strip().lower().split())
    return bool(normalized) and not normalized.startswith("no error log found")


def _candidate_identity_hash(candidate: CandidateRecord) -> str:
    return canonical_hash(
        {"source": candidate.source, "canonical": candidate.canonical_smiles}
    )


def candidate_canonical_key(candidate: CandidateRecord) -> str:
    """Candidate key that does not depend on its source."""

    return canonical_hash({"canonical": candidate.canonical_smiles.strip()})


def _dedupe_and_validate_candidates(
    candidates: list[CandidateRecord],
) -> list[CandidateRecord]:
    seen: set[str] = set()
    out: list[CandidateRecord] = []
    for candidate in candidates:
        if not candidate.canonical_smiles.strip():
            raise ValueError(
                f"candidate {candidate.candidate_hash!r} has blank canonical_smiles"
            )
        if _candidate_identity_hash(candidate) != candidate.candidate_hash:
            raise ValueError(
                f"candidate {candidate.candidate_hash!r} does not match its "
                "canonical identity"
            )
        canonical_key = candidate_canonical_key(candidate)
        if canonical_key in seen:
            continue
        seen.add(canonical_key)
        out.append(candidate)
    return out


def _measurement_pid(candidate: CandidateRecord) -> str:
    return f"mcp_{candidate.candidate_hash[:24]}"


def _executor_run_pid(executor: AdeptExecutor, job_id: str) -> str | None:
    """The run ID of a job, if it is known."""

    jobs = getattr(executor, "_jobs", None)
    if not isinstance(jobs, dict):
        return None
    info = jobs.get(job_id)
    if not isinstance(info, dict):
        return None
    if info.get("run_pid_trusted") is False:
        return None
    run_pid = info.get("run_pid")
    return run_pid.strip() if isinstance(run_pid, str) and run_pid.strip() else None


def _executor_missing_job_registry_entry(executor: AdeptExecutor, job_id: str) -> bool:
    """True if the wrapper does not know this job."""

    saw_registry = False
    for attr in ("_jobs", "_submitted_jobs", "status_by_job", "_completed_jobs"):
        registry = getattr(executor, attr, None)
        if isinstance(registry, dict):
            saw_registry = True
            if job_id in registry:
                return False
        elif isinstance(registry, (set, list, tuple)):
            saw_registry = True
            if job_id in registry:
                return False
    return saw_registry


def _poll_status(
    executor: AdeptExecutor,
    job: AdeptMeasurementJob,
) -> Literal["submitted", "queued", "running", "completed", "failed"]:
    props = [prop.property for prop in job.properties]
    try:
        try:
            status = executor.poll_status(
                job.job_id,
                pid=job.pid,
                required_properties=props,
                run_pid=job.run_pid,
            )
        except TypeError:
            try:
                status = executor.poll_status(
                    job.job_id,
                    pid=job.run_pid or job.pid,
                    required_properties=props,
                )
            except TypeError:
                status = executor.poll_status(job.job_id)
    except Exception:  # noqa: BLE001
        return "failed"
    if status in ("submitted", "queued", "running", "completed", "failed"):
        return status
    return "failed"


def _get_results(
    executor: AdeptExecutor,
    job: AdeptMeasurementJob,
) -> dict[str, ComputedProperty]:
    props = [prop.property for prop in job.properties]
    try:
        try:
            return executor.get_results(
                job.pid,
                props,
                job_id=job.job_id,
                run_pid=job.run_pid,
            )
        except TypeError:
            try:
                return executor.get_results(job.pid, props, job_id=job.job_id)
            except TypeError:
                return executor.get_results(job.pid, props)
    except Exception:  # noqa: BLE001
        return {}


# Allowed characters of a quality note
_SAFE_QUALITY_NOTE = re.compile(r"[A-Za-z0-9 ._-]{1,80}")


def _bounded_quality_note(note: object) -> str | None:
    if not isinstance(note, str):
        return None
    s = note.strip()
    return s if _SAFE_QUALITY_NOTE.fullmatch(s) else None


def _computed_for(
    raw: dict[str, ComputedProperty],
    prop: PropertyType,
) -> ComputedProperty | None:
    value = raw.get(prop.value)
    if value is None:
        value = raw.get(prop)  # type: ignore[arg-type]
    return value if isinstance(value, ComputedProperty) else None


def _has_finite_value(computed: ComputedProperty) -> bool:
    if computed.value is None:
        return False
    try:
        return math.isfinite(float(computed.value))
    except (TypeError, ValueError):
        return False


def _evidence(
    job: AdeptMeasurementJob,
    prop: ResolvedAdeptProperty,
) -> AdeptMeasurementEvidence:
    return AdeptMeasurementEvidence(
        method=prop.method,
        pid=job.pid,
        run_pid=job.run_pid,
        job_id=job.job_id,
        result_file=prop.result_file,
    )


def _value_from_missing(
    job: AdeptMeasurementJob,
    prop: ResolvedAdeptProperty,
    *,
    status: Literal["missing", "failed", "running", "queued", "submitted"],
) -> AdeptMeasurementValue:
    resolved_status: Literal["missing", "failed", "running", "queued"]
    resolved_status = "queued" if status == "submitted" else status
    return AdeptMeasurementValue(
        candidate_id=job.candidate_id,
        candidate_hash=job.candidate_hash,
        property=prop.property,
        method=prop.method,
        status=resolved_status,
        evidence=_evidence(job, prop),
    )


def _value_from_computed(
    job: AdeptMeasurementJob,
    prop: ResolvedAdeptProperty,
    computed: ComputedProperty,
) -> AdeptMeasurementValue:
    return AdeptMeasurementValue(
        candidate_id=job.candidate_id,
        candidate_hash=job.candidate_hash,
        property=prop.property,
        method=prop.method,
        status="success",
        value=computed.value,
        std=computed.std,
        unit=computed.unit,
        quality_note=_bounded_quality_note(computed.quality_note),
        evidence=_evidence(job, prop),
    )
