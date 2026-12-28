# PolyCoSci MCP server

PolyCoSci lets an LLM agent search for polymers and test them with all-atom molecular dynamics (MD). The agent works through the tools of this MCP server. One round goes like this:

1. The agent chooses a chemical family and writes it as a SMARTS query.
2. A graph neural network (GNN) trained on MD data ranks the polymers in that family.
3. The agent chooses a batch and gives a reason for each polymer. The server seals the batch before any MD starts.
4. The server runs the MD on your computing cluster.
5. The agent learns whether each polymer was above, near, or below the target. It uses this to plan the next round. It never sees a measured value.

The method is described in [PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics](https://arxiv.org/abs/2612.19022).

You can use it in two ways. The **extension** for Claude Desktop and Claude Code searches a library and ranks polymers with the GNN, without MD (sections 1 and 2). A **campaign** runs the full loop with MD on your cluster (section 3).

| Folder or file | Content |
|---|---|
| `polycosci/` | the MCP server |
| `scripts/` | the start scripts of the server, and `run_agent.py`, which starts the agent of a campaign |
| `prompts/` | the instructions for the agent |
| `external/ADEPT/` | the MD workflow that runs on the cluster |
| `external/PolyGraphMT/` | the GNN and its trained models |
| `server.py`, `manifest.json`, `.claude-plugin/` | the package for Claude Desktop and Claude Code |

## 1. Install the extension

You need Linux or a Mac with Apple silicon.

**Claude Desktop.** Download [polycosci.mcpb](https://github.com/An-xu/polycosci-mcp/releases/latest/download/polycosci.mcpb) and open the file.

**Claude Code.** Install [uv](https://docs.astral.sh/uv/getting-started/installation/), and then the plugin:

```bash
claude plugin install polycosci --marketplace An-xu/polycosci-mcp
```

At the first start, the server installs its Python packages in the background, which can take a few minutes. Until then the tools answer `not_ready`.

**The library.** The extension has one setting, the polymer library. Without it, the server is a demo with six polymers and made-up property values. To search [PI1M](https://github.com/RUIMINMA1996/PI1M), a library of about one million polymers, download it:

```bash
curl -L -O https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M.csv
```

In Claude Desktop, choose the file in the settings of the extension. In Claude Code, run the install command again with the path:

```bash
claude plugin install polycosci --marketplace An-xu/polycosci-mcp --config library="$PWD/PI1M.csv"
```

You can also use your own list. Write a CSV file with a column `smiles`. Each entry is a repeat unit with two `*` for the connection points, such as `*CC(*)c1ccccc1`. A list with more than 200,000 lines is read like PI1M: the server leaves out lines that are not valid SMILES and polymers from the training data of the GNN.

## 2. Try it

**Demo.** Without a library, ask:

> Use PolyCoSci. Run one round with server_info, resolve, freeze, adept_oracle_run, adept_oracle_collect, and certify_round, and explain each step.

**Search.** With PI1M, ask:

> Use PolyCoSci. How many polymers in the library contain a pyrrolidone ring? Show the 10 that the GNN ranks highest for thermal conductivity.

The first time, the server reads the whole library. This takes a few minutes, and until then the tools answer `not_ready`. The server saves the result next to the file, so the next start is faster. Counting or ranking a family takes one to two minutes, because the server goes through the full library.

## 3. Run a campaign with MD

You need a cluster with Sun Grid Engine (`qsub`) and LAMMPS. Plan one to two days on 48 CPU cores for each polymer.

A campaign does not use the extension, because its agent must not see your files or the measured values. The script `run_agent.py` starts this agent in an empty folder with only the tools of the server.

### 3.1 Prepare your computer (once)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Claude Code](https://code.claude.com/docs). Then run:

```bash
git clone https://github.com/An-xu/polycosci-mcp.git
cd polycosci-mcp
uv sync
cp polycosci/config/default.yaml.example polycosci/config/default.yaml
mkdir -p data keys runs
curl -L -o data/PI1M.csv https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M.csv
```

### 3.2 Prepare the cluster (once)

Copy the MD workflow to the cluster:

```bash
scp -r external/ADEPT YOUR_USERNAME@cluster.example.edu:/path/to/ADEPT
```

On the cluster, follow steps 1 to 4 of [external/ADEPT/README.md](external/ADEPT/README.md). They set up the Python environment and PySIMM, load LAMMPS, and create the results folder. Then edit the block at the top of `submit.sh` for your cluster.

Test the workflow with one polymer before you start a campaign. This command builds polypropylene, the second polymer in `SMILES.csv`, and calculates its density and thermal conductivity:

```bash
qsub -t 2-2 -v DO_MONO_ELECTRONIC=0,DO_DC=0,DO_TG=0,DO_VISC=0,DO_EMD=0 submit.sh
```

When it is done, `POLYMER_DATA/RESULTS/TC_MD.csv` has one new row.

### 3.3 Enter your cluster settings

Edit `polycosci/config/default.yaml` on your computer. Set the host, your username, the path of the ADEPT folder, and the queue, parallel environment, and number of cores.

The server logs in by itself, so `ssh` must work without asking for anything. Test it with the same full host name that you wrote in the file. Short names from `~/.ssh/config` do not work here.

```bash
ssh YOUR_USERNAME@cluster.example.edu 'bash -lc "cd /path/to/ADEPT && ls submit.sh && which qsub"'
```

If your cluster needs a password, install `sshpass`, save the password in a file that only you can read (`chmod 600`), and set `ssh_password_file`.

### 3.4 Set the targets

Create the folder `runs/my-run` and write the file `targets.json` in it. The targets go from easy to hard. This example has two targets for thermal conductivity (kappa):

```json
{
  "rungs": [
    {"property": "kappa", "objective": "maximize", "threshold": 0.45, "boundary_band": 0.02, "unit": "W/m-K", "constraints": []},
    {"property": "kappa", "objective": "maximize", "threshold": 0.50, "boundary_band": 0.02, "unit": "W/m-K", "constraints": []}
  ],
  "rule": "advance_on_certified_true",
  "params": {}
}
```

A polymer is a hit when its value is above `threshold + boundary_band`. When a round has a hit, the campaign moves on to the next target. If the hit also reaches higher targets, the campaign skips them.

### 3.5 Prepare and sign the run

The server starts MD only with a signed grant. The grant fixes the targets, the library, and the largest number of calculations and rounds. The agent cannot change them.

Create your signing key once, and never share `grant_signing.pem`:

```bash
uv run python -m polycosci.governance.loop_grant keygen --private-out keys/grant_signing.pem --public-out keys/grant_signing.pub.pem
```

Then prepare and sign the run. This example allows 80 polymers in at most 8 rounds. `--arena-label` is the name of the campaign, and `--nonce` is any text that you use for one grant only:

```bash
POLYCOSCI_PI1M_CSV=data/PI1M.csv uv run python -m polycosci.governance.prepare_run \
  --claim-ladder runs/my-run/targets.json --budget-cap 80 --max-rounds 8 \
  --approver "your name" --nonce my-run-1 --arena-label my-run --out-dir runs/my-run

uv run python -m polycosci.governance.loop_grant sign --request runs/my-run/grant_request.json \
  --out runs/my-run/run.grant.json --key keys/grant_signing.pem --valid-days 90 --yes
```

The preparation reads the whole library and takes a few minutes.

### 3.6 Run the rounds

Choose and submit a batch:

```bash
uv run scripts/run_agent.py runs/my-run select
```

The MD now runs on the cluster, and your computer can be off. Collect the results later, for example once a day:

```bash
uv run scripts/run_agent.py runs/my-run collect
```

As long as calculations are running, `collect` reports how many are left and stops. When all are done, it certifies the round and shows the category of each polymer. Then run `select` again for the next round.

The campaign is over when the agent reports `ladder_complete: true`, which means that the last target is reached, or when the budget or the rounds are used up.

Useful options are `--batch 20` for a larger batch (the default is 10), `--model` for another Claude model (the default is `claude-opus-4-8`, the model in the paper), and `--show` to print the instructions without starting the agent.

A `select` session can take from a few minutes to about half an hour. Every time the agent counts or ranks a family, the server goes through the full library, which takes one to two minutes. Ranking takes about 10 more seconds per 1,000 polymers in the family, and a family can have at most 20,000.

### 3.7 Look at the results

| File | Content |
|---|---|
| `runs/my-run/agent/` | the instructions and the full output of every agent session |
| `runs/my-run/audit/event_log.jsonl` | the tool calls of the last session |
| `runs/my-run/audit/snapshots/` | the tool calls and the grant of every session |
| `runs/my-run/audit/frozen_card_*.json` | the query and the reasons of each round, sealed before the MD |
| `runs/my-run/audit/round_verdict_*.json` | the verdict of each round |
| `runs/my-run/audit/round_registry.json` | the polymers and the MD evidence of each round, with the measured values |
| `POLYMER_DATA/RESULTS/TC_MD.csv` on the cluster | the measured thermal conductivities |

Every polymer gets one of these categories:

| Category | Meaning |
|---|---|
| `hit` | above `threshold + boundary_band` |
| `hit_out_of_window` | a hit, but another property is outside its range in `constraints` |
| `boundary` | within `boundary_band` of the target |
| `md_negative` | below the target |
| `no_claim` | the value is too noisy (relative error above 25%), or the run did not use the requested settings |
| `verifier_envelope_failure` | the MD workflow could not build the polymer |
| `promising`, `not_eligible`, `infra_failure` | the calculation did not finish |

The last three rows say nothing about the property of the polymer.

Do not copy measured values into the instructions of a running campaign, because then the agent no longer works blind.

## What the agent of a campaign can see

`run_agent.py` starts Claude Code in an empty folder without its built-in tools, so the agent cannot open files, run commands, or use the web. It stops if it finds any other tool.

| The agent sees | The agent does not see |
|---|---|
| the structures in the library | measured values |
| the order of the polymers in the GNN ranking | the predicted values |
| how many calculations are finished | results of single polymers before the round is certified |
| the category of each polymer after the round is certified | your files and the cluster |

The files in `prompts/` are general versions of the instructions that we used for the paper. They contain no chemistry advice and no results.

## Run a campaign on your own polymers

To run a campaign on your own list instead of PI1M, write the CSV file as in section 1 and add `--candidates my_polymers.csv` to the `prepare_run` command. The rest stays the same. The MD workflow cannot build some structures, and `prompts/select.txt` lists them.

## If something goes wrong

- **`n_submitted` is 0.** The server could not log in to the cluster, or `qsub` refused the job. This does not use the budget. Test the login as in step 3.3 and check the queue settings. Then run `collect`, which submits the polymers of this round again.
- **Claude Code does not show the tools of the extension.** Type `/mcp`, choose `polycosci`, and reconnect.
- **The server of a campaign did not start.** `run_agent.py` prints the server's own message, which names the missing file or setting.
- **A calculation fails.** The server runs it again, up to three attempts in total. The polymer still uses one unit of the budget. If all attempts fail, its category is in one of the last two rows of the table in section 3.7.

## Paper and credits

```bibtex
@article{xu2026polycosci,
  title   = {PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics},
  author  = {Xu, Guoyue and Zhang, Renzheng and Liu, Yuhan and Alosious, Sobin and Jia, Mengzhao and Wang, Zehong and Ouyang, Qian and Ye, Yanfang and Jiang, Meng and Luo, Tengfei},
  journal = {arXiv preprint arXiv:2612.19022},
  year    = {2026}
}
```
