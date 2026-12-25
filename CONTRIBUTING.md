# Contributing

## Setup

Install [cplan](https://github.com/coburg-as-lab/cplan) first, then:

```bash
pip install -e ".[planning,server,dev]"
pre-commit install
```

## Checks

```bash
ruff check . && ruff format --check .
mypy
pytest
```

CI runs the same on Python 3.9 and 3.11. On 3.9 the tests of the MCP servers are left out, because the MCP SDK
needs 3.10. The tests need neither a simulator nor Claude.

## Conventions

- **Coordinates:** x to the right, y forward, metres, ego at the origin; waypoints every 0.5 s (as in cplan).
- **Python:** 3.9 syntax everywhere except `server.py`; type hints throughout (mypy strict), Google-style
  docstrings.
- **Dependencies:** `actions.py`, `messages.py`, `bridge.py` and `server.py` must import without cplan and
  numpy, because the server may run in an environment without them.
- **What the agent sees is part of the result.** A change to the observation text, the images, the tool
  descriptions or `driver_brief.md` can change how well it drives. It needs a new closed-loop comparison (see
  [Evaluation](docs/evaluation.md)).
- **UniAD adapter:** a change to `examples/hugsim/uniad_adapter/` must not change UniAD's inputs unless that is
  the point of the change. A replay without a model shows the effect
  ([how](examples/hugsim/README.md#test-without-a-model)).
