# AI Experiment Lab

2D artificial-life lab: Python/NumPy engine in `src/evolab`, browser front end in `web/`.

## Commands
- `uv run pytest`, `uv run ruff format .`, `uv run ruff check .`
- `uv run evolab baselines experiments/baseline.toml`
- In `web/`: `npm run build`, then `npm test` (tests the build, needs network for Pyodide)

## Rules
- Engine modules import only NumPy and the standard library, because they also run on Pyodide.
  PyTorch code goes in `src/evolab/rl/`.
- State arrays are shaped `(worlds, agents, ...)`. Each world has its own generator: results must not
  depend on the batch.
- Keep `energy == start_energy + gained - spent` true whenever an energy flow is added.
- Compare learned behaviour with `policies.BASELINES`. Worlds or runs are the samples, not agents.
- Write down the hypothesis and metric of an experiment before running it; report negative results.
