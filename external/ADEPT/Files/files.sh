#!/bin/bash

#==============================================================
# Per-PID workflow (sourced by submit.sh)
#==============================================================

# Use initial_dir from environment (set in submit.sh), or fall back to current dir
initial_dir="${initial_dir:-$PWD}"

# ---------------- Helpers ----------------
is_true() {
  case "$(echo "${1:-0}" | tr '[:upper:]' '[:lower:]')" in
    1|y|yes|true|on) return 0 ;; *) return 1 ;;
  esac
}

is_number() {
  [[ "${1:-}" =~ ^-?[0-9]+([.][0-9]+)?$ ]]
}

# Path to Python Tg predictor (MLP + MACCS), inside 3.Analysis
PREDICT_TG_SCRIPT="${PREDICT_TG_SCRIPT:-$initial_dir/3.Analysis/predict_tg.py}"

# Predicted Tg (K) of a PID from predict_tg.py, or nothing if the prediction fails
get_tg_for_pid() {
  local pid="$1"
  local script="$PREDICT_TG_SCRIPT"

  # Check predictor script exists
  if [[ ! -f "$script" ]]; then
    echo "[WARN] Tg predictor script not found: $script" >&2
    return 0
  fi

  # Run Python predictor; expect a single numeric Tg on stdout
  local val
  val=$(python "$script" "$pid" 2>/dev/null | head -n1 | tr -d '[:space:]')

  # Validate and print Tg (K) with 2 decimals, or return empty on failure
  if [[ -n "$val" ]] && is_number "$val"; then
    awk -v t="$val" 'BEGIN { printf "%.2f\n", t + 0 }'
  else
    echo "[WARN] Tg predictor returned no valid value for PID=$pid" >&2
    return 0
  fi
}

#==============================================================
# --- PID of this job ---
#==============================================================

# If PID is already provided (single-job mode), run workflow
if [[ -n "${PID:-}" ]]; then
  echo "[INFO] PID already set (${PID}); running workflow."
else
  # CSV mode: require SGE_TASK_ID and map it to SMILES.csv
  if [[ -z "${SGE_TASK_ID:-}" ]]; then
    echo "[ERROR] No PID and no SGE_TASK_ID found."
    echo "       Submit as an array job, e.g.: qsub -t 1-N submit.sh"
    exit 1
  fi

  line=$((CSV_START_LINE + SGE_TASK_ID - 1))
  PID=$(sed -n "${line}p" "$SMILES_FILE" | cut -d',' -f1 | tr -d '\r')
  echo "[INFO] CSV mode: ${SMILES_FILE} line ${line} → PID=${PID}"
fi


# Stop without a PID
if [[ -z "$PID" ]]; then
  echo "[ERROR] No PID resolved! Exiting."
  exit 1
fi

#==============================================================
# --- Columns that identify the run ---
#==============================================================
#
# The update_*.py scripts write these variables to every row in POLYMER_DATA/RESULTS:
#   RUN_PID, CANONICAL_PID, JOB_ID, JOB_TS_UTC

# JOB_ID comes from SGE; without SGE it is made from the host name and the time
if [[ -z "${JOB_ID:-}" ]]; then
  JOB_ID="local-$(hostname -s)-$$-$(date -u +%s)"
fi
export JOB_ID

JOB_TS_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export JOB_TS_UTC
# RUN_PID is the PID of this job, with its suffix
RUN_PID="$PID"
export RUN_PID

echo "[INFO] Provenance contract: RUN_PID=$RUN_PID JOB_ID=$JOB_ID JOB_TS_UTC=$JOB_TS_UTC"

#==============================================================
# --- PID without the suffix ---
#==============================================================
#
# The PID of a job can end with _<8 lowercase hex>. CANONICAL_PID is the PID without this
# suffix; it goes into the PID column in POLYMER_DATA/RESULTS.
if [[ "$PID" =~ _[a-f0-9]{8}$ ]]; then
  CANONICAL_PID="${PID%_[a-f0-9][a-f0-9][a-f0-9][a-f0-9][a-f0-9][a-f0-9][a-f0-9][a-f0-9]}"
else
  CANONICAL_PID="$PID"
fi
export CANONICAL_PID
if [[ "$PID" != "$CANONICAL_PID" ]]; then
  echo "[INFO] Run-scoped PID=$PID; canonical=$CANONICAL_PID (shared CSVs will be normalized to canonical)"
fi

#==============================================================
# --- Helpers for writing to RESULTS ---
#==============================================================

RESULTS_DIR_ABS="$initial_dir/POLYMER_DATA/RESULTS"
RESULTS_LOCK="$RESULTS_DIR_ABS/.writer.lock"
RESULTS_SENTINEL="$RESULTS_DIR_ABS/.provenance_migrated.json"

# Stop if migrate_results_headers.py has not been run for the results folder
require_provenance_sentinel() {
  if [[ ! -f "$RESULTS_SENTINEL" ]]; then
    echo "[FATAL] provenance migration sentinel is missing: $RESULTS_SENTINEL"
    echo "[FATAL] run this once from the workflow root before submitting jobs:"
    echo "[FATAL]   python3 scripts/migrate_results_headers.py POLYMER_DATA/RESULTS"
    echo "[FATAL] shared-CSV writers will also refuse to run until this exists."
    exit 1
  fi
}

# Run a command while holding the lock of the results folder, so that one job writes at a time
#
# Usage:
#   with_results_lock python ../../../3.Analysis/update_TC.py "$PID"
with_results_lock() {
  mkdir -p "$RESULTS_DIR_ABS"
  if command -v flock >/dev/null 2>&1; then
    (
      flock -x 9 || exit 1
      "$@"
    ) 9>"$RESULTS_LOCK"
  else
    # Without flock: use a lock folder and wait up to 60 s
    local lockdir="$RESULTS_LOCK.lockdir"
    local waited=0
    while ! mkdir "$lockdir" 2>/dev/null; do
      sleep 1
      waited=$((waited + 1))
      if (( waited >= 60 )); then
        echo "[WARN] with_results_lock: timed out waiting for $lockdir" >&2
        return 1
      fi
    done
    ( "$@" )
    local rc=$?
    rmdir "$lockdir" 2>/dev/null
    return $rc
  fi
}

# Replace the PID of this job in the first column of a result file with the canonical PID
# (call it through with_results_lock)
normalize_results_pid() {
  local csv="$1"
  [[ -f "$csv" && "$PID" != "$CANONICAL_PID" ]] || return 0

  local tmp
  tmp="$(mktemp "${csv}.XXXXXX")"
  awk -F',' -v suff="$PID" -v canon="$CANONICAL_PID" '
    BEGIN { OFS = "," }
    NR == 1 { print; next }
    {
      if ($1 == suff) { $1 = canon }
      print
    }
  ' "$csv" > "$tmp" && mv "$tmp" "$csv" || rm -f "$tmp"
}

#==============================================================
# --- Workflow (per PID) with property toggles ---
#==============================================================

# Check the results folder
require_provenance_sentinel

# Step 1: Monomer Electronic Properties (DFT, uses only the monomer SMILES)
if is_true "$DO_MONO_ELECTRONIC"; then
  echo "[RUN ] Monomer electronic for $PID"
  mkdir -p "POLYMER_DATA/MONOMER_ELECTRONIC/$PID"
  cd "POLYMER_DATA/MONOMER_ELECTRONIC/$PID"
  python "../../../1.AmorphousGeneration/electronic_properties.py" "$PID" "$NSLOTS"
  with_results_lock python "../../../3.Analysis/update_ep.py" "$PID"
  cd "$initial_dir"
else
  echo "[SKIP] Monomer electronic disabled (DO_MONO_ELECTRONIC=$DO_MONO_ELECTRONIC)"
fi

# Step 2: Amorphous Polymer Generation (APG)
if is_true "$DO_APG"; then
  method_norm="$(echo "$CHARGE_METHOD" | tr '[:lower:]' '[:upper:]')"
  case "$method_norm" in
    RESP)      apg_script="APG_resp.py" ;;
    GASTEIGER) apg_script="APG_gas.py"  ;;
    *)
      echo "[ERROR] CHARGE_METHOD must be RESP or GASTEIGER (got: '$CHARGE_METHOD')"
      exit 1
      ;;
  esac

  echo "[RUN ] APG for $PID with $method_norm charges ($apg_script)"
  cd 1.AmorphousGeneration
  python "$apg_script" "$PID" "$NSLOTS"
  cd "$initial_dir"

  # --- APG Validation ---
  MODEL_FILE="POLYMER_DATA/MODEL/${PID}/amorphous_polymer_${PID}.lmps"
  if [ ! -f "$MODEL_FILE" ] || [ ! -s "$MODEL_FILE" ]; then
    echo "[FATAL] APG failed for $PID — no model file: $MODEL_FILE"
    echo "[FATAL] Cannot proceed without amorphous polymer structure. Exiting."
    exit 1
  fi
  echo "[OK  ] APG model verified: $MODEL_FILE ($(wc -c < "$MODEL_FILE") bytes)"
else
  echo "[SKIP] APG disabled (DO_APG=$DO_APG)"
fi

# Step 3: Optimization
if is_true "$DO_OPT"; then
  echo "[RUN ] Optimization for $PID"
  mkdir -p "POLYMER_DATA/OPTIMIZATION/$PID"
  cd "POLYMER_DATA/OPTIMIZATION/$PID"
  mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_eq1.in" -var name "$PID"
  # --- eq1 Validation ---
  if [ ! -f "${PID}_eq1.data" ] || [ ! -s "${PID}_eq1.data" ]; then
    echo "[FATAL] eq1 failed for $PID — no eq1.data produced"
    exit 1
  fi
  echo "[OK  ] eq1 complete: ${PID}_eq1.data"

  mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_eq2.in" -var name "$PID"
  # --- eq2 Validation ---
  if [ ! -f "${PID}_eq2.data" ] || [ ! -s "${PID}_eq2.data" ]; then
    echo "[FATAL] eq2 failed for $PID — no eq2.data produced"
    exit 1
  fi
  echo "[OK  ] eq2 complete: ${PID}_eq2.data"
  python "../../../3.Analysis/calc_Rg.py" "$PID"
  python "../../../3.Analysis/calc_density.py" "$PID"
  with_results_lock python "../../../3.Analysis/update_Rg_dens.py" "$PID"
  cd "$initial_dir"
else
  echo "[SKIP] Optimization disabled (DO_OPT=$DO_OPT)"
fi

# Step 4: Thermal Conductivity
if is_true "$DO_TC"; then
  echo "[RUN ] TC for $PID"
  mkdir -p "POLYMER_DATA/THERMAL_CONDUCTIVITY/$PID"
  cd "POLYMER_DATA/THERMAL_CONDUCTIVITY/$PID"
  mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_TC.in" -var name "$PID"
  tc_lmp_rc=$?
  # --- The run must have finished: LAMMPS writes "Total wall time" at the end ---
  if [ "$tc_lmp_rc" -ne 0 ]; then
    echo "[FATAL] TC NEMD (lmp) exited $tc_lmp_rc for $PID — not a clean run; refusing to write a kappa"
    exit 1
  fi
  if [ ! -s "${PID}_TC.log" ] || ! grep -q "Total wall time" "${PID}_TC.log"; then
    echo "[FATAL] TC NEMD for $PID did not finish (no LAMMPS 'Total wall time' in TC.log) — refusing to write a kappa"
    exit 1
  fi
  python "../../../3.Analysis/calc_TC.py" "$PID" || { echo "[FATAL] calc_TC.py failed for $PID (no valid TC windows)"; exit 1; }
  with_results_lock python "../../../3.Analysis/update_TC.py" "$PID"
  cd "$initial_dir"
else
  echo "[SKIP] TC disabled (DO_TC=$DO_TC)"
fi

# Step 5: Glass Transition Temperature (Tg, uses predicted Tg from predict_tg.py)
if is_true "$DO_TG"; then
  TG_VAL="$(get_tg_for_pid "$PID")"
  if [[ -z "$TG_VAL" ]]; then
    echo "[SKIP] Tg: no Tg predicted for PID=$PID (predict_tg.py returned nothing) → skipping Tg LAMMPS run."
  else
    echo "[RUN ] Tg for $PID using Tg=${TG_VAL} K"
    mkdir -p "POLYMER_DATA/GLASS_TRANSITION/$PID"
    cd "POLYMER_DATA/GLASS_TRANSITION/$PID"
    mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_Tg.in" \
          -var name "$PID" -var Tg_input "$TG_VAL"
    python "../../../3.Analysis/calc_Tg.py" "$PID" "$TG_VAL"
    with_results_lock python "../../../3.Analysis/update_Tg.py" "$PID"
    cd "$initial_dir"
  fi
else
  echo "[SKIP] Tg disabled (DO_TG=$DO_TG)"
fi

# Step 6: Viscosity (uses predicted Tg from predict_tg.py)
if is_true "$DO_VISC"; then
  TG_VAL="$(get_tg_for_pid "$PID")"
  if [[ -z "$TG_VAL" ]]; then
    echo "[SKIP] Viscosity: no Tg predicted for PID=$PID (predict_tg.py returned nothing) → skipping viscosity LAMMPS run."
  else
    echo "[RUN ] Viscosity for $PID using Tg=${TG_VAL} K"
    mkdir -p "POLYMER_DATA/VISCOSITY/$PID"
    cd "POLYMER_DATA/VISCOSITY/$PID"
    mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_visc.in" \
          -var name "$PID" -var Tg "$TG_VAL"
    with_results_lock python "../../../3.Analysis/update_visc.py" "$PID"
    cd "$initial_dir"
  fi
else
  echo "[SKIP] Viscosity disabled (DO_VISC=$DO_VISC)"
fi

# Step 7: Dielectric Constant
if is_true "$DO_DC"; then
  echo "[RUN ] Dielectric constant for $PID"
  mkdir -p "POLYMER_DATA/DIELECTRIC_CONSTANT/$PID"
  cd "POLYMER_DATA/DIELECTRIC_CONSTANT/$PID"
  mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_dc.in" -var name "$PID"
  python "../../../3.Analysis/calc_DC.py" "$PID"
  with_results_lock python "../../../3.Analysis/update_DC.py" "$PID"
  cd "$initial_dir"
else
  echo "[SKIP] Dielectric constant disabled (DO_DC=$DO_DC)"
fi

# Step 8: EMD (bundle: Cp, alpha, modulus, etc. from an EMD run)
if is_true "$DO_EMD"; then
  echo "[RUN ] EMD for $PID"
  mkdir -p "POLYMER_DATA/EMD/$PID"
  cd "POLYMER_DATA/EMD/$PID"
  mpirun -n "$NSLOTS" lmp -in "../../../2.Simulations/lammps_emd.in" -var name "$PID"

  # Post-process: modulus, Cp, alpha from EMD trajectory
  python "../../../3.Analysis/calc_modulus.py" "$PID"
  with_results_lock python "../../../3.Analysis/update_modulus.py" "$PID"
  python "../../../3.Analysis/calc_Cp_alphaP.py" "$PID"
  with_results_lock python "../../../3.Analysis/update_Cp_alphaP.py" "$PID"
  with_results_lock python "../../../3.Analysis/update_alphaT.py" "$PID"

  cd "$initial_dir"
else
  echo "[SKIP] EMD disabled (DO_EMD=$DO_EMD)"
fi

# Replace the PID of this job in every result file with the canonical PID
_normalize_all_results_csvs() {
  for csv in "$RESULTS_DIR_ABS"/*.csv; do
    [[ -f "$csv" ]] || continue
    normalize_results_pid "$csv"
  done
}
if [[ "$PID" != "$CANONICAL_PID" ]]; then
  echo "[INFO] Normalizing shared RESULTS/*.csv: $PID → $CANONICAL_PID"
  with_results_lock _normalize_all_results_csvs
fi

echo "Workflow complete for PID=$PID"
