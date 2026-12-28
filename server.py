"""Start the PolyCoSci MCP server for a client such as Claude Desktop or Claude Code.

POLYCOSCI_LIBRARY is a file with the polymers to search, such as PI1M.csv or your own list. Without it
the server is a demo with six polymers and made-up property values. It never runs MD; campaigns with MD
start with scripts/run_agent.py.

A client waits only a short time for the start of a server. So the server answers at once, and installs
missing packages and loads the library in the background.
"""
import importlib
import os
import subprocess
import sys
import tempfile
from collections.abc import MutableMapping
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# A file with more lines is read like PI1M, which writes a cache next to it for the next start
LARGE_LIBRARY = 200_000


def choose_mode(env: MutableMapping[str, str]) -> None:
    """Replace the POLYCOSCI variables in ``env`` with the ones for the library or the demo."""
    library = env.get("POLYCOSCI_LIBRARY", "").strip()
    for name in [name for name in env if name.startswith("POLYCOSCI_")]:
        del env[name]
    if not library:
        env["POLYCOSCI_MCP_MODE"] = "demo"
        # Every demo session writes its log and verdicts to a new folder
        env["POLYCOSCI_MCP_EVENT_LOG"] = str(Path(tempfile.mkdtemp(prefix="polycosci-demo-"), "session.jsonl"))
        return
    path = Path(library).expanduser()
    if not path.is_file():
        sys.exit(f"The library {path} is not a file.")
    env["POLYCOSCI_MCP_MODE"] = "search"
    env["POLYCOSCI_CONFIG"] = str(ROOT / "polycosci/config/default.yaml.example")  # paths of the GNN
    with path.open("rb") as file:
        large = next(islice(file, LARGE_LIBRARY, None), None) is not None
    if large:
        env["POLYCOSCI_UNIVERSE_SOURCE"] = "pi1m"
        env["POLYCOSCI_PI1M_CSV"] = str(path)
    else:
        env["POLYCOSCI_ELIGIBLE_UNIVERSE"] = str(path)


def install_packages() -> None:
    """Install the packages that ``uv run --only-group start`` leaves out."""
    command = [os.environ.get("UV", "uv"), "sync", "--frozen", "--inexact", "--project", str(ROOT)]
    # Standard output belongs to the client
    if subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr).returncode:
        raise RuntimeError(
            "uv could not install the Python packages. Check the network, and then restart the server."
        )
    importlib.invalidate_caches()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "polycosci/src"))
    from polycosci.governance.mcp_stdio_main import main

    choose_mode(os.environ)
    sys.exit(main(install=install_packages))
