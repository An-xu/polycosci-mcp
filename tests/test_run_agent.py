"""Check the start script of the agent without starting an agent: python tests/test_run_agent.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from polycosci.governance.contracts import CertificateStatus

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/run_agent.py"
MEASURED = 0.123456


def entry(name: str) -> dict:
    return {
        "authorized": [{"candidate_hash": f"hash_{name}", "smiles": f"*{name}*"}],
        "collected": {f"hash_{name}": [{"kappa": MEASURED}]},
    }


def show(step: str, rounds: dict, certified: list) -> subprocess.CompletedProcess:
    """Run the script with --show on a made-up campaign folder."""
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        (run / "audit").mkdir()
        grant = {"grant_content_hash": "g", "claim_ladder_hash": "l", "arena_label": "a", "max_rounds": 2}
        (run / "run.grant.json").write_text(json.dumps(grant))
        (run / "claim_ladder.json").write_text(json.dumps({"rungs": [{"threshold": 0.45}]}))
        registry = {"rounds": rounds, "rung_ledger": certified}
        (run / "audit/round_registry.json").write_text(json.dumps(registry))
        result = subprocess.run([sys.executable, SCRIPT, run, step, "--show"], capture_output=True, text=True)
        assert not (run / "driver_mcp.json").exists()  # --show writes nothing
        return result


def test_start_script() -> None:
    first, second = {"seal_z": entry("CC")}, {"seal_a": entry("CO")}
    certified_first = [["seal_z", 0, True], ["seal_z", 1, True]]  # one round can reach two targets

    text = show("select", first, certified_first).stdout
    assert "Round 1, seal seal_z" in text and "hash_CC = *CC*" in text
    assert str(MEASURED) not in text

    refused = show("select", first | second, certified_first)
    assert refused.returncode != 0 and "Round 2 is not certified yet" in refused.stderr

    text = show("collect", first | second, certified_first).stdout
    assert "Round 2, seal seal_a" in text and "hash_CO = *CO*" in text and "seal_z" not in text
    assert str(MEASURED) not in text

    done = show("select", first | second, [*certified_first, ["seal_a", 1, False]])
    assert done.returncode != 0 and "All 2 rounds" in done.stderr


def test_every_category_is_explained() -> None:
    for name in ("prompts/select.txt", "prompts/collect.txt", "README.md"):
        text = (REPO / name).read_text()
        assert [status.value for status in CertificateStatus if status.value not in text] == [], name


def test_polymer_list_ends_with_a_line_break() -> None:
    assert (REPO / "external/ADEPT/SMILES.csv").read_bytes().endswith(b"\n")  # the server adds lines to it


if __name__ == "__main__":
    test_start_script()
    test_every_category_is_explained()
    test_polymer_list_ends_with_a_line_break()
    print("ok")
