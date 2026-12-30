# AI Experiment Lab

2D artificial-life lab: Python/NumPy engine in `src/evolab`, browser front end in `web/`.

## Commands
- `uv run pytest`, `uv run ruff format .`, `uv run ruff check .`
- `uv run evolab baselines experiments/baseline.toml`
- `uv run evolab train experiments/foraging.toml --seeds 0-4 --jobs 5`, then
  `uv run evolab evaluate runs/foraging --jobs 4` (`experiments/smoke.toml` is the quick check)
- `uv run evolab export runs/foraging --results experiments/results/foraging.json` rebuilds
  `web/public/data`; needed after changing `replay.py` or the engine. Keep that folder under 5 MB.
- `uv run evolab study experiments/giving.toml --seeds 0-19 --jobs 4 --save experiments/results/giving.json`
  (same for `heavy`, `competition` and `groups`; about an hour each, continues if interrupted), then
  `uv run evolab export-study runs/<study> --show <conditions> --results <files> --out web/public/data/<page>`
  (the three full commands are in the README)
- In `web/`: `npm run build`, then `npm test` (tests the build, needs network for Pyodide)

## Rules
- Engine modules import only NumPy and the standard library, because they also run on Pyodide.
  PyTorch code goes in `src/evolab/rl/`.
- State arrays are shaped `(worlds, agents, ...)`. Each world has its own generator: results must not
  depend on the batch.
- Keep `energy == start_energy + gained - spent` true whenever an energy flow is added.
- Derive every random generator in evolution from (purpose, seed, generation), so resumed runs match
  uninterrupted ones. Tune on seeds from 100 up; seeds 0-99 are for reported results.
- `web/src/replay.ts` mirrors the file format of `replay.py` and the network of `brains.py`; change them
  together. `viewer.spec.ts` compares them.
- Conditions of a study differ only in what they test: same genomes, lives and generations. `family` is
  how many copies of a genome share a world; agents cannot recognise kin.
- `cooperation.html`, `competition.html` and `groups.html` in `web/` state results in words: check them, and
  the README, when `experiments/results/` changes.
- New world rules are off by default and must leave earlier genomes and recordings bitwise identical.
- Colours live in `web/src/style.css`: violet is always a creature, pink always food.
- Compare learned behaviour with `policies.BASELINES`. Worlds or runs are the samples, not agents.
- Write down the hypothesis and metric of an experiment before running it; report negative results.
