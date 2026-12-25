# Evaluation

How well Claude drives with these tools in [HUGSIM](https://github.com/hyzhou404/HUGSIM), a closed-loop
simulator with rendered cameras, and how we checked that the MCP version drives like the implementation the
results come from. UniAD v2.0 is the perception in all rows, and nothing was trained for the task.

## Results on HUGSIM

HD-Score, mean over all 436 scenarios. *Planned* is HUGSIM's official score. *Realized* judges
time-to-collision, comfort, collisions and road departures on the path the car really drove; HUGSIM has no
code for it, so this is our implementation of the description in the literature. It gives UniAD 2.9 points
more than published, so compare realized scores with other papers only roughly.

| Driver | Planned | Realized |
|---|---|---|
| UniAD's own plan | 29.4 | 42.3 |
| hybrid A* with trajectory optimisation, no model (435 scenarios) | 40.4 | 49.0 |
| Claude Opus 5.6, implementation before MCP | 57.1 | 64.5 |
| **Claude Opus 5.6 through MCP, this repository** | **58.6** | **66.0** |

What to keep in mind:

- The two Claude rows are two complete runs. In the implementation before MCP, Claude got the same text and images
  as a message and answered with JSON. Their difference is within what chance explains, see the next section.
- Claude ran with effort `medium`, once per scenario and row. Single drives vary a lot.
- We developed the tools on 40 of the 436 scenarios, and looked at crashes of an earlier version on all of them.
  Without the 40, the planned score is 58.9.
- HUGSIM ran with the two corrections in `run_closed_loop.py` and 16 corrected scenario files, see the
  [example](../examples/hugsim/README.md).

## Does the MCP version drive the same?

| Check | Result |
|---|---|
| Same recorded frames and same decisions, without a simulator: 15 nuScenes scenes | trajectories, texts and images identical |
| Public cplan 0.1.0 against the version of the experiments: 15 other nuScenes scenes, 603 steps | trajectories, texts and images identical |
| UniAD adapter against the earlier client: 3 HUGSIM drives, 72 steps | inputs identical; outputs differ only as much as between two runs of the earlier client (forecasts by less than 0.0001 m, single cells of the occupancy grid) |
| Drives repeated in HUGSIM with the logged decisions, no model: 20 scenarios | 55.8 → 51.8 (−4.0 ± 3.9) |
| Claude Opus 5.6 driving through MCP: all 436 scenarios, planned | 57.1 → 58.6 (+1.5 ± 1.2) |
| The same drives, realized | 64.5 → 66.0 (+1.5 ± 1.3) |

± is the standard error of the mean difference. The repeated drives and the drives with Claude ran with
exactly the example in this repository.

- **Repeated drives:** 12 of 20 get the same score. One drive went differently: `0000_3600_3800_medium_01` fell from
  93.6 to 15.9. Without it the mean goes from 53.8 to 53.7 (−0.1 ± 0.3), and the largest difference
  is 2.8 points.
- **The drive that differs:** we repeated it 4 more times with the earlier UniAD client (17 to 45 points) and
  4 times with the adapter of this repository (25 to 47 points). So the adapter is not the reason. Logged
  decisions do not react when the car is somewhere else than in the logged drive, and this scenario punishes that.
  Claude, which does react, got 94.7 points there through MCP.
- **Why drives are not exactly repeatable:** HUGSIM's controller stops after 50 ms of wall-clock time, so a busy
  machine gives a slightly less accurate result (up to a few mm/s per step), and UniAD on a GPU adds
  smaller differences. Both can grow during a drive. The implementation before MCP varied in the same way.
- **Claude through MCP:** it drives as well as before; the small gain can be chance. Claude decides differently each
  time: compared with the earlier drive, 37 scenarios gained more than 20 points and 29 lost more than 20.

One difference is intended: with MCP, Claude can call `preview_action` to check an action the observation does
not list.

## By dataset and difficulty

*Before* is the implementation before MCP. The scores of every scenario are in
[hugsim_scores.csv](hugsim_scores.csv), where `development` marks the 40 development scenarios and
`planned_repeated` the drives repeated without a model.

| | Scenarios | Planned, before | Planned, MCP | Difference | Realized, before | Realized, MCP |
|---|---|---|---|---|---|---|
| nuScenes | 88 | 64.0 | 63.8 | −0.3 ± 2.7 | 73.3 | 74.4 |
| PandaSet | 127 | 64.1 | 66.8 | +2.7 ± 1.9 | 71.5 | 73.8 |
| KITTI-360 | 113 | 34.5 | 37.5 | +3.0 ± 2.5 | 41.8 | 44.7 |
| Waymo | 108 | 66.8 | 66.7 | −0.1 ± 2.6 | 72.9 | 72.4 |
| easy | 80 | 78.5 | 80.0 | +1.5 ± 2.3 | 85.5 | 86.3 |
| medium | 157 | 70.8 | 71.4 | +0.5 ± 1.8 | 78.5 | 78.7 |
| hard | 96 | 45.2 | 48.8 | +3.7 ± 3.4 | 52.7 | 56.9 |
| extreme | 103 | 30.6 | 31.4 | +0.8 ± 2.3 | 37.9 | 39.5 |
| **all** | 436 | 57.1 | 58.6 | +1.5 ± 1.2 | 64.5 | 66.0 |
