#!/usr/bin/env python3
"""Start the agent for one step of a campaign.

    uv run scripts/run_agent.py RUN_DIR select     choose a batch, seal it, and submit it to MD
    uv run scripts/run_agent.py RUN_DIR collect    collect the MD results and certify the round

The agent is Claude Code without its built-in tools, started in an empty folder. It can use only the
tools of the PolyCoSci server, so it cannot read the measured values.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from string import Template

REPO = Path(__file__).resolve().parents[1]
SERVER = "polycosci-governance-real"


def read_rounds(run: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The certified rounds in order and the open rounds, as {seal: "hash = SMILES" lines}."""
    path = run / "audit/round_registry.json"
    if not path.exists():
        return {}, {}
    registry = json.loads(path.read_text())
    polymers = {
        seal: "\n".join(f"  {c['candidate_hash']} = {c['smiles']}" for c in entry["authorized"])
        for seal, entry in registry["rounds"].items()
    }
    order = dict.fromkeys(seal for seal, _rung, _certified in registry.get("rung_ledger", []))
    certified = {seal: polymers[seal] for seal in order if seal in polymers}
    return certified, {seal: text for seal, text in polymers.items() if seal not in certified}


def write_server_config(run: Path, grant: dict) -> Path:
    """Write driver_mcp.json, or return the one that an earlier session of this campaign wrote."""
    config = run / "driver_mcp.json"
    if config.exists():
        return config
    env = {
        "POLYCOSCI_LOOP_GRANT": run / "run.grant.json",
        "POLYCOSCI_CLAIM_LADDER": run / "claim_ladder.json",
        "POLYCOSCI_GRANT_HASH": grant["grant_content_hash"],
        "POLYCOSCI_GRANT_PUBKEY": REPO / "keys/grant_signing.pub.pem",
        "POLYCOSCI_GRANT_BUDGET": run / "run.grant.json.budget.json",
        "POLYCOSCI_CONFIG": REPO / "polycosci/config/default.yaml",
        "POLYCOSCI_MCP_EVENT_LOG": run / "audit/event_log.jsonl",
        "POLYCOSCI_MCP_AUDIT_ROOT": run / "audit/snapshots",
        "POLYCOSCI_ADAPTIVE_DISCLOSURE": "1",  # adds unseal_round, which shows categories only
    }
    own_polymers = run / "eligible_universe.json"  # exists after prepare_run --candidates
    if own_polymers.exists():
        env["POLYCOSCI_ELIGIBLE_UNIVERSE"] = own_polymers
    else:
        env["POLYCOSCI_UNIVERSE_SOURCE"] = "pi1m"
        env["POLYCOSCI_PI1M_CSV"] = REPO / "data/PI1M.csv"
    server = {
        "command": "bash",
        "args": [str(REPO / "scripts/run_governance_mcp_real.sh")],
        "env": {name: str(value) for name, value in env.items()},
    }
    config.write_text(json.dumps({"mcpServers": {SERVER: server}}, indent=2))
    return config


def run_agent(command: list[str], config: Path, log: Path) -> int:
    """Run the agent, save its full output, and print its text and tool calls as they arrive."""
    prefix = f"mcp__{SERVER}__"
    # Time limit for the start of the server, in milliseconds
    env = os.environ | {"MCP_TIMEOUT": "600000"}
    with tempfile.TemporaryDirectory() as empty, log.open("w") as out:
        agent = subprocess.Popen(
            command, cwd=empty, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True
        )
        for line in agent.stdout:
            out.write(line)
            out.flush()
            if not line.startswith("{"):
                print(line, end="")
                continue
            event = json.loads(line)
            if event.get("subtype") == "init":
                other = [tool for tool in event["tools"] if not tool.startswith(prefix)]
                if other:
                    agent.kill()
                    sys.exit(f"stopped, because the agent has other tools: {other}")
                if not event["tools"]:
                    agent.kill()
                    print("The server did not start. Its own message is:", file=sys.stderr)
                    server = json.loads(config.read_text())["mcpServers"][SERVER]
                    subprocess.run(["bash", *server["args"]], env=os.environ | server["env"], stdin=subprocess.DEVNULL)
                    return 1
            if event.get("type") == "assistant":
                for block in event["message"]["content"]:
                    if block["type"] == "text":
                        print(block["text"], flush=True)
                    elif block["type"] == "tool_use":
                        print(f"[{block['name'].removeprefix(prefix)}]", flush=True)
        return agent.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("step", choices=["select", "collect"])
    parser.add_argument("--batch", type=int, default=10, help="largest number of polymers in a batch (default 10)")
    parser.add_argument("--model", default="claude-opus-4-8")
    parser.add_argument("--show", action="store_true", help="print the instructions and the command, start nothing")
    args = parser.parse_args()

    run = args.run_dir.resolve()
    grant = json.loads((run / "run.grant.json").read_text())
    ladder = json.loads((run / "claim_ladder.json").read_text())
    certified, still_open = read_rounds(run)
    if args.step == "select":
        if still_open:
            sys.exit(f"Round {len(certified) + 1} is not certified yet. Run the collect step first.")
        if len(certified) >= grant["max_rounds"]:
            sys.exit(f"All {grant['max_rounds']} rounds of this grant are used.")
        shown = certified
    else:
        if not still_open:
            sys.exit("There is no open round. Run the select step first.")
        shown = dict(list(still_open.items())[:1])

    history = "\n".join(
        f"Round {number}, seal {seal}\nPolymers (candidate hash = SMILES):\n{polymers}"
        for number, (seal, polymers) in enumerate(shown.items(), 1 if args.step == "select" else len(certified) + 1)
    )
    instructions = Template((REPO / f"prompts/{args.step}.txt").read_text()).substitute(
        targets="\n".join(f"{i}: {json.dumps(rung)}" for i, rung in enumerate(ladder["rungs"])),
        ladder_hash=grant["claim_ladder_hash"],
        arena=grant["arena_label"],
        model=args.model,
        batch=args.batch,
        history=history or "None. This is the first round.",
        seal=next(iter(still_open), ""),
    )
    command = [
        "claude", "-p", instructions,
        "--tools", "",  # no built-in tools
        "--strict-mcp-config", "--mcp-config", str(run / "driver_mcp.json"),
        "--allowedTools", f"mcp__{SERVER}__*",
        "--setting-sources", "project",
        "--model", args.model,
        "--output-format", "stream-json", "--verbose",
    ]
    if args.show:
        print(instructions)
        print(shlex.join(["claude", "-p", "<the instructions above>", *command[3:]]))
        return 0
    config = write_server_config(run, grant)
    log = run / "agent" / f"{datetime.now():%Y%m%d-%H%M%S}_{args.step}.jsonl"
    log.parent.mkdir(exist_ok=True)
    log.with_suffix(".txt").write_text(instructions)
    return run_agent(command, config, log)


if __name__ == "__main__":
    sys.exit(main())
