#!/usr/bin/env bash
# Start the PolyCoSci MCP server in raw mode over stdio. This mode measures properties of given
# candidates with MD under a signed grant. It does not certify.
#
# Required environment variables:
#   POLYCOSCI_LOOP_GRANT            path to the signed LoopGrant JSON
#   POLYCOSCI_ELIGIBLE_UNIVERSE     path to the JSON file with the candidates of the grant
#   POLYCOSCI_RAW_ADEPT_PROPERTIES  the properties that may be measured, e.g. 'tc,density'
#   POLYCOSCI_GRANT_HASH            the grant_content_hash that was printed when the grant was signed
#   POLYCOSCI_GRANT_PUBKEY          the ed25519 public key: a PEM file or the PEM text
#   POLYCOSCI_CONFIG                config file with an adept block (default: polycosci/config/default.yaml)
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
export POLYCOSCI_MCP_MODE=raw

# Check the required variables
_missing=()
for _var in POLYCOSCI_LOOP_GRANT POLYCOSCI_ELIGIBLE_UNIVERSE; do
  _val="${!_var:-}"
  if [[ -z "$_val" ]]; then
    _missing+=("$_var (unset)")
  elif [[ ! -f "$_val" ]]; then
    _missing+=("$_var -> $_val (no such file)")
  fi
done
if [[ -z "${POLYCOSCI_RAW_ADEPT_PROPERTIES:-}" ]]; then
  _missing+=("POLYCOSCI_RAW_ADEPT_PROPERTIES (unset — the measurement-property allow-list, e.g. 'tc,density')")
fi
# The hash of the grant
if [[ -z "${POLYCOSCI_GRANT_HASH:-}" ]]; then
  _missing+=("POLYCOSCI_GRANT_HASH (unset — export the grant_content_hash printed at signing time)")
fi
# The public key
if [[ -z "${POLYCOSCI_GRANT_PUBKEY:-}" ]]; then
  _missing+=("POLYCOSCI_GRANT_PUBKEY (unset — point at the committed ed25519 public key, e.g. keys/grant_signing.pub.pem, or inline the PEM)")
fi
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
  echo "[polycosci-mcp] RAW measurement mode UNAVAILABLE — missing required artifact(s):" >&2
  for _m in "${_missing[@]}"; do echo "[polycosci-mcp]   - $_m" >&2; done
  echo "[polycosci-mcp] Raw mode needs a signed LoopGrant + its eligible universe + a property" >&2
  echo "[polycosci-mcp] allow-list + an adept cluster config. NOT falling back to demo." >&2
  exit 3
fi

echo "[polycosci-mcp] launching RAW measurement (grant-gated, no-certification) governance MCP server" >&2
exec "$VENV_PY" -m polycosci.governance.mcp_stdio_main "$@"
