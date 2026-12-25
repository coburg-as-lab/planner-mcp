# Tools and action space

This page describes the driving tools (`planner-mcp serve` and `planner-mcp demo`). The one tool of
`planner-mcp plan` is described [at the end](#plan_path).

## MCP tools

| Tool | Arguments | Returns |
|---|---|---|
| `observe` | none | the current situation: camera image, bird's-eye view, text |
| `drive` | `planner`, `turn`, `speed`, `lane`, `reason` | drives for one second, then the next situation |
| `preview_action` | `planner`, optional `turn`, `speed`, `lane`, `show_view` | facts about an action, without driving it |

`drive` returns the next situation, so an agent needs one call per decision. `observe` is only needed at the
start, or after a restart. Until the simulator reaches the next decision step, both calls block. Calling
`drive` or `preview_action` before the current situation has been seen is an error that asks for `observe`.
When the drive is over, every tool returns the reason.

The server also offers the prompt `driver_brief`, the system prompt we use for driving
([source](../planner_mcp/prompts/driver_brief.md)).

## Actions

| Part | Values |
|---|---|
| `planner` | `hybrid_astar_optim`, `rrt_star_optim`, `lattice` |
| `turn` | `auto`, `hard_left`, `light_left`, `straight`, `light_right`, `hard_right` |
| `speed` | `auto`, `stop` 0, `creep` 2, `slow` 4, `medium` 7, `fast` 10 m/s, `brake` |
| `lane` | `keep`, `half_left`, `half_right` (2 m), `change_left`, `change_right` (3.5 m) |

- **`turn`** bends the planner's reference line. A turn that contradicts the navigation command is replaced
  by the nearest allowed one, and the text says so.
- **`speed`** is an aim. The planner still slows down for obstacles.
- **`brake`** keeps the planner's path and brakes at 3 m/s² to standstill. `stop` is gentler.
- **`lane`** other than `keep` replaces the planner by a sideways shift. Nothing avoids obstacles during the
  shift. The same value has to be repeated until the shift is finished.

## What an observation contains

1. The front camera, with front-left and front-right below. Missing if the simulator has no cameras.
2. A bird's-eye view with the drivable area, objects, their predicted and measured motion, and the
   candidate trajectories A, B, C, …
3. Text: time, speed, navigation command, previous action and reason, and one line per candidate.

The candidates are each planner on its own, and the current planner with every allowed turn, every speed and
every lane change. For each one the text gives the end point, mean and final speed, the smallest gap to
another object (once with the predicted motion, once with objects keeping their measured velocity), a warning
if the car would be hit within 8 s, and the share of the plan on the drivable area.

![Bird's-eye view with candidate plans](assets/birds_eye_view.png)

*Bird's-eye view in the demo world: a parked car ahead (red), an oncoming car whose measured motion is the black
arrow, and candidate plans A, B, C, …*

## plan_path

`planner-mcp plan` serves a single tool without state. It searches a path for a car on an open plane.

| Argument | Meaning |
|---|---|
| `start`, `goal` | positions `[x, y]` in metres, 5 to 45 m apart |
| `planner` | `hybrid_astar` (default) or `rrt_star`, the path searches of the driving planners |
| `obstacles` | list of `{"x", "y", "radius"}`, standing and round |
| `steps` | number of segments, default 10 |

It returns `points`, `length`, `reached` and `min_gap`. The search can fail or come too close: use a path
only if `reached` is true and `min_gap` is positive (or null, if no obstacle is near). At the start the car
faces the goal. The path has no timing.
