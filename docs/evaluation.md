# Evaluation

How well Claude drives with these tools in [HUGSIM](https://github.com/hyzhou404/HUGSIM), a closed-loop
simulator with rendered cameras, and how we checked that the MCP version drives like the implementation the
results come from. UniAD v2.0 is the perception in all rows, and nothing was trained for the task.

## Results on HUGSIM

HD-Score, mean over all 436 scenarios. *Planned* judges the plan of every step, *realized* the path the car
really drove (from [TerraTransfer](https://arxiv.org/abs/2606.17386), with HUGSIM's own route completion). Both come
from the published scorers of [HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage) (commit `52efb72`), see
[How we score](#how-we-score).

| Driver | Planned | Realized |
|---|---|---|
| UniAD's own plan | 30.3 | 41.5 |
| hybrid A* with trajectory optimisation, no model (435 scenarios) | 42.3 | 48.7 |
| Claude Opus 5.6, implementation before MCP | 59.2 | 63.9 |
| Claude Opus 5.5 through MCP, this repository | 48.1 | 52.5 |
| Claude Sonnet 5.6 through MCP, this repository | 56.9 | 62.6 |
| **Claude Opus 5.6 through MCP, this repository** | **60.1** | **65.2** |

What to keep in mind:

- The two rows with Opus 5.6 are two complete runs. In the implementation before MCP, Claude got the same text
  and images as a message and answered with JSON. Their difference is within what chance explains, see
  [below](#does-the-mcp-version-drive-the-same).
- Claude ran with effort `medium`, once per scenario and row. Single drives vary a lot.
- We developed the tools on 40 of the 436 scenarios, and looked at crashes of an earlier version on all of them.
  Without the 40, the planned score is 60.6.
- HUGSIM ran with the two corrections in `run_closed_loop.py` and 16 corrected scenario files, see the
  [example](../examples/hugsim/README.md).

## How we score

HUGSIM's own scorer judges only plans, and it has two errors that HUGSIM_garage corrects: its box for hits on the
static scene lies above the car instead of around it, and it judges each plan from the position one step after
the plan was made. So we scored our saved drives with the code of HUGSIM_garage. We converted only the saved frames,
because HUGSIM stores the position after a step and HUGSIM_garage the position before it.

- **Checks:** with the two errors switched back on, that code gives exactly HUGSIM's own score for every drive. HUGSIM_garage
  reports 29.8 planned and 39.4 realized for UniAD; our run of UniAD gets 30.3 and 41.5.
- **What still differs from results made with HUGSIM_garage:** its controller is changed as well. That affects how the
  car drives, so scoring cannot correct for it.
- **Correction of earlier numbers:** until 26 December 2026 this page gave 58.6 planned and 66.0 realized for Claude Opus 5.6.
  The planned score came from HUGSIM's scorer. The realized score came from our own implementation, which had the
  wrong box as well and missed the moment of contact in about half of the collisions. The drives are the same.

## How much depends on the model?

A lot. All models got the same tools, texts and images. Difference in points, mean over all scenarios:

| | Planned | Realized |
|---|---|---|
| Opus 5.6 against Sonnet 5.6 | +3.2 ± 1.3 | +2.6 ± 1.4 |
| Opus 5.6 against Opus 5.5 | +12.0 ± 1.5 | +12.7 ± 1.6 |
| Sonnet 5.6 against Opus 5.5 | +8.8 ± 1.4 | +10.1 ± 1.5 |

The two 5.6 models get further than Opus 5.5 and choose differently:

| Mean over the drives | Opus 5.5 | Sonnet 5.6 | Opus 5.6 |
|---|---|---|---|
| Route completed | 57 % | 68 % | 70 % |
| Decisions that change lane or move half a lane aside | 9 % | 15 % | 20 % |
| Decisions with speed `fast` | 1 % | 9 % | 11 % |
| Decisions with speed `brake` | 16 % | 13 % | 9 % |

The table describes the differences; it does not prove what causes them.

## Does the MCP version drive the same?

| Check | Result |
|---|---|
| Same recorded frames and same decisions, without a simulator: 15 nuScenes scenes | trajectories, texts and images identical |
| Public cplan 0.1.0 against the version of the experiments: 15 other nuScenes scenes, 603 steps | trajectories, texts and images identical |
| UniAD adapter against the earlier client: 3 HUGSIM drives, 72 steps | inputs identical; outputs differ only as much as between two runs of the earlier client (forecasts by less than 0.0001 m, single cells of the occupancy grid) |
| Drives repeated in HUGSIM with the logged decisions, no model: 20 scenarios | 58.8 → 55.3 (−3.6 ± 3.8) |
| Claude Opus 5.6 driving through MCP: all 436 scenarios, planned | 59.2 → 60.1 (+0.9 ± 1.2) |
| The same drives, realized | 63.9 → 65.2 (+1.3 ± 1.3) |

± is the standard error of the mean difference. The repeated drives and the drives with Claude ran with
exactly the example in this repository.

- **Repeated drives:** 13 of 20 get the same score. One drive went differently: `0000_3600_3800_medium_01` fell from
  92.4 to 16.2. Without it the mean goes from 57.1 to 57.4 (+0.3 ± 0.4), and the largest difference
  is 5.8 points.
- **The drive that differs:** we repeated it 4 more times with the earlier UniAD client (16 to 43 points) and
  4 times with the adapter of this repository (24 to 44 points). So the adapter is not the reason. Logged
  decisions do not react when the car is somewhere else than in the logged drive, and this scenario punishes that.
  Claude, which does react, got 94.5 points there through MCP.
- **Why drives are not exactly repeatable:** HUGSIM's controller stops after 50 ms of wall-clock time, so a busy
  machine gives a slightly less accurate result (up to a few mm/s per step), and UniAD on a GPU adds
  smaller differences. Both can grow during a drive. The implementation before MCP varied in the same way.
- **Claude through MCP:** it drives as well as before; the small gain can be chance. Claude decides differently each
  time: compared with the earlier drive, 37 scenarios gained more than 20 points and 34 lost more than 20.

One difference is intended: with MCP, Claude can call `preview_action` to check an action the observation does
not list.

## By dataset and difficulty

All columns are Claude Opus 5.6. *Before* is the implementation before MCP. The scores of every scenario are in
[hugsim_scores.csv](hugsim_scores.csv): `mcp` is Opus 5.6, `sonnet56` Sonnet 5.6 and `opus55`
Opus 5.5 through MCP, `development` marks the 40 development scenarios, and `planned_repeated` the drives repeated without a model. All scores there are the corrected ones.

| | Scenarios | Planned, before | Planned, MCP | Difference | Realized, before | Realized, MCP |
|---|---|---|---|---|---|---|
| nuScenes | 88 | 64.1 | 63.0 | −1.1 ± 2.8 | 71.7 | 72.4 |
| PandaSet | 127 | 66.0 | 68.2 | +2.2 ± 2.0 | 71.1 | 73.4 |
| KITTI-360 | 113 | 36.9 | 40.3 | +3.4 ± 2.6 | 41.1 | 44.3 |
| Waymo | 108 | 70.6 | 68.9 | −1.7 ± 2.7 | 73.0 | 71.7 |
| easy | 80 | 82.6 | 83.5 | +0.9 ± 2.6 | 84.7 | 85.6 |
| medium | 157 | 71.9 | 71.7 | −0.2 ± 1.8 | 77.9 | 77.7 |
| hard | 96 | 46.8 | 49.9 | +3.1 ± 3.6 | 52.2 | 56.1 |
| extreme | 103 | 33.3 | 33.8 | +0.5 ± 2.4 | 37.3 | 38.8 |
| **all** | 436 | 59.2 | 60.1 | +0.9 ± 1.2 | 63.9 | 65.2 |
