#!/usr/bin/env bash
# Start the PolyCoSci MCP server in real mode over stdio. This mode runs MD on the cluster under a
# signed grant and certifies the results.
#
# Required environment variables:
#   POLYCOSCI_LOOP_GRANT       path to the signed LoopGrant JSON (loop_grant sign --yes)
#   the objective, one of:
#     POLYCOSCI_CLAIM_SPEC     path to the ClaimSpec JSON of the grant
#     POLYCOSCI_CLAIM_LADDER   path to the ClaimLadder JSON of the grant
#   the library, one of:
#     POLYCOSCI_UNIVERSE_SOURCE=pi1m   the full PI1M
#     POLYCOSCI_ELIGIBLE_UNIVERSE      path to the JSON file with the candidates of the grant
#   POLYCOSCI_GRANT_HASH       the grant_content_hash that was printed when the grant was signed
#   POLYCOSCI_GRANT_PUBKEY     the ed25519 public key: a PEM file or the PEM text
#   POLYCOSCI_CONFIG           config file with an adept block (default: polycosci/config/default.yaml)
# Optional:
#   POLYCOSCI_SUBMISSION_LEDGER   path to the ledger of submitted jobs
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Find the Python environment: $POLYCOSCI_VENV_PY, then .venv here, then in the main checkout
# when this folder is a git worktree.
VENV_PY="${POLYCOSCI_VENV_PY:-$REPO/.venv/bin/python}"
if [[ ! -x "$VENV_PY" ]]; then
  CG="$(git -C "$REPO" rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "$CG" ]]; then
    case "$CG" in
      /*) MAIN_ROOT="$(dirname "$CG")" ;;
      *)  MAIN_ROOT="$(cd "$REPO/$(dirname "$CG")" 2>/dev/null && pwd || true)" ;;
    esac
    if [[ -n "${MAIN_ROOT:-}" && -x "$MAIN_ROOT/.venv/bin/python" ]]; then
      VENV_PY="$MAIN_ROOT/.venv/bin/python"
    fi
  fi
fi
if [[ ! -x "$VENV_PY" ]]; then
  echo "[polycosci-mcp] FATAL: there is no Python environment in .venv. Run 'uv sync' in $REPO." >&2
  exit 3
fi
export PYTHONPATH="$REPO/polycosci/src${PYTHONPATH:+:$PYTHONPATH}"
export POLYCOSCI_MCP_MODE=real

# Check the required variables
_required=(POLYCOSCI_LOOP_GRANT)
_missing=()
# The objective: exactly one of the two
if [[ -n "${POLYCOSCI_CLAIM_SPEC:-}" && -n "${POLYCOSCI_CLAIM_LADDER:-}" ]]; then
  _missing+=("POLYCOSCI_CLAIM_SPEC and POLYCOSCI_CLAIM_LADDER are BOTH set — real mode requires EXACTLY ONE (ambiguous about the objective the grant authorized; unset one)")
elif [[ -n "${POLYCOSCI_CLAIM_LADDER:-}" ]]; then
  _required+=(POLYCOSCI_CLAIM_LADDER)
elif [[ -n "${POLYCOSCI_CLAIM_SPEC:-}" ]]; then
  _required+=(POLYCOSCI_CLAIM_SPEC)
else
  _missing+=("POLYCOSCI_CLAIM_SPEC or POLYCOSCI_CLAIM_LADDER (neither set — real mode requires EXACTLY ONE: the full ClaimSpec OR ClaimLadder the grant authorized)")
fi
# The library: a file, unless it is PI1M
if [[ "$(printf '%s' "${POLYCOSCI_UNIVERSE_SOURCE:-}" | tr '[:upper:]' '[:lower:]')" != "pi1m" ]]; then
  _required+=(POLYCOSCI_ELIGIBLE_UNIVERSE)
fi
# The hash of the grant
if [[ -z "${POLYCOSCI_GRANT_HASH:-}" ]]; then
  _missing+=("POLYCOSCI_GRANT_HASH (unset — export the grant_content_hash printed at signing time)")
fi
# The public key
if [[ -z "${POLYCOSCI_GRANT_PUBKEY:-}" ]]; then
  _missing+=("POLYCOSCI_GRANT_PUBKEY (unset — point at the committed ed25519 public key, e.g. keys/grant_signing.pub.pem, or inline the PEM)")
fi
for _var in "${_required[@]}"; do
  _val="${!_var:-}"
  if [[ -z "$_val" ]]; then
    _missing+=("$_var (unset)")
  elif [[ ! -f "$_val" ]]; then
    _missing+=("$_var -> $_val (no such file)")
  fi
done
# The config file
_have_config=0
if [[ -n "${POLYCOSCI_CONFIG:-}" ]]; then
  _have_config=1
elif [[ -f "$REPO/polycosci/config/default.yaml" ]]; then
  _have_config=1
elif [[ -n "${MAIN_ROOT:-}" && -f "$MAIN_ROOT/polycosci/config/default.yaml" ]]; then
  _have_config=1
fi
if [[ "$_have_config" -eq 0 ]]; then
  _missing+=("POLYCOSCI_CONFIG (unset and no polycosci/config/default.yaml with an adept cluster block)")
fi
if [[ ${#_missing[@]} -gt 0 ]]; then
  echo "[polycosci-mcp] REAL mode UNAVAILABLE — missing required authorization artifact(s):" >&2
  for _m in "${_missing[@]}"; do echo "[polycosci-mcp]   - $_m" >&2; done
  echo "[polycosci-mcp] Real mode needs a signed LoopGrant + its ClaimSpec + the frozen eligible" >&2
  echo "[polycosci-mcp] universe + an adept cluster config. NOT falling back to demo." >&2
  echo "[polycosci-mcp] See README.md, 'Run a campaign with MD', for the exact setup." >&2
  exit 3
fi

# stdout carries the MCP messages, so this line goes to stderr
echo "[polycosci-mcp] launching REAL (grant-gated ADEPT) governance MCP server" >&2
exec "$VENV_PY" -m polycosci.governance.mcp_stdio_main "$@"
