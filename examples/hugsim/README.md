# HUGSIM

Closed-loop driving in the [HUGSIM](https://github.com/hyzhou404/HUGSIM) simulator. HUGSIM renders the cameras,
[UniAD](https://github.com/OpenDriveLab/UniAD) perceives, Claude chooses, and cplan's planners drive. Everything
that connects them is in this folder; HUGSIM and UniAD themselves are used unchanged.

## What you need

| | Version we used | Notes |
|---|---|---|
| HUGSIM | commit `62c690d` | with its environment and scenes; set the data paths in `configs/sim/*_base.yaml` |
| UniAD | v2.0, commit `609ee08` | with its environment (Python 3.9) and the weights `uniad_base_e2e.pth` |
| cplan | 0.1.0 | installed in UniAD's environment |
| Claude Code | 2.1.355 | logged in |
| GPU | 48 GB | HUGSIM and UniAD share it; we did not try smaller ones |

UniAD's environment also needs this package's planning part, and the MCP server needs an environment with
Python 3.10 or newer:

```bash
/path/to/uniad/venv/bin/pip install --no-deps git+https://github.com/coburg-as-lab/cplan
/path/to/uniad/venv/bin/pip install "numba>=0.56" "casadi>=3.6" threadpoolctl
python3.11 -m venv server-venv && server-venv/bin/pip install -e "../..[server]"
```

`--no-deps` keeps the versions of numpy and OpenCV that UniAD needs.

## Run

```bash
cp site.env.example site.env      # and fill in the paths
./run_scenario.sh /path/to/scene-0038-medium-01.yaml my_run --model claude-opus-5-6 --effort medium
```

Results are in `$HUGSIM_OUTPUTS/my_run/<dataset>_uniad/<scene>_<mode>/`: `eval.json` with HUGSIM's own scores
(our [evaluation](../../docs/evaluation.md#how-we-score) uses corrected ones), and `planner_mcp/` with one line per simulator step and one JSON file and two images per decision.

`run_list.sh <list> <chunks> <index>` runs many scenarios and skips finished ones. A line of the list is
`<scenario.yaml> TAB <tag> TAB <client flags>`.

A drive has 20 to 100 decisions, each with two images, and uses the Claude account that is logged in. Try one
scenario first.

16 of HUGSIM's 436 scenario files stop with an error before the drive starts and need a small correction in a
copy: replace `- max_t: 25` with `- {}` in the 15 PandaSet files `*-medium-02.yaml`, whose vehicle controller does
not know it, and change `start_velo: 1R` to `1` in Waymo's `scene-140045460035-hard-00.yaml`.

## Test without a model

Any finished run can be repeated without Claude. The decisions are read from its logs and go through the MCP
server like those of a model:

```bash
./run_scenario.sh <scenario.yaml> replay --agent replay --replay <finished run>/planner_mcp/decisions
python compare.py $HUGSIM_OUTPUTS/my_run $HUGSIM_OUTPUTS/replay --replay
```

HUGSIM with UniAD is not exactly repeatable, so small differences are normal and can grow, see the
[evaluation](../../docs/evaluation.md#does-the-mcp-version-drive-the-same).

## Files

| File | Purpose |
|---|---|
| `client.py` | answers HUGSIM's observations: perception, driving session, MCP server, Claude |
| `uniad_adapter/` | UniAD as perception: input, model, 0.5 s history, conversion to a perception frame |
| `run_closed_loop.py` | starts HUGSIM with two corrections in memory (heading of the plan, missing last command) |
| `replay_agent.py` | repeats a finished drive through the MCP server, without a model |
| `compare.py` | compares two sets of runs scenario by scenario |

## Another perception system

Only `uniad_adapter/` knows UniAD. Another system needs a class like `UniadPerception` with a method
`perceive(observation, info)` that returns cplan's `PerceptionFrame` and the camera images.

## Licenses

`uniad_adapter/observation.py` and `uniad_adapter/heads.py` adapt code from
[UniAD_SIM](https://github.com/hyzhou404/UniAD_SIM) and UniAD, both under the
[Apache License 2.0](uniad_adapter/LICENSE-APACHE-2.0). `traj2control` in `run_closed_loop.py` is HUGSIM's
function (MIT) with a fix. Everything else is under this repository's MIT license.
