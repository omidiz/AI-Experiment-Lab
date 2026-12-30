# AI Experiment Lab

A small 2D world whose inhabitants sense, move, eat and, in the coming stages, learn. The aim is
to answer questions such as *does cooperation appear on its own?* with controlled, repeatable
experiments, and to let anyone watch the result in a browser.

**Status:** the world and its hand-written baselines work. Nothing learns yet.

## Try it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv run evolab baselines experiments/baseline.toml
```

This runs 20 worlds of 32 agents for 1000 steps with three behaviours that involve no learning:

| Behaviour | Food eaten per agent (mean ± sd over worlds) | Alive at the end |
|---|---|---|
| `random`: random moves | 5.75 ± 0.52 | 79% |
| `straight`: blind, full speed ahead | 10.23 ± 0.68 | 59% |
| `greedy`: turn towards the closest visible food | 40.25 ± 4.27 | 99% |

An evolved agent has to beat `straight` to show that it uses its senses, and is doing well once it
approaches `greedy`.

## The world

- A square with joined edges. Food regrows at a random place as soon as it is eaten.
- Living and moving cost energy. An agent whose energy reaches zero dies.
- Each agent sees 8 directions around itself: the closest food and the closest other agent in each,
  plus its own energy and speed.
- It controls two things: how fast to go and how much to turn.
- If several agents reach the same food, the closest one gets it.

The same seed always gives the same history. All settings are in
[`src/evolab/config.py`](src/evolab/config.py), and files in `experiments/` override them.

## One engine, two places

The engine is plain Python and NumPy. The browser runs the same source through
[Pyodide](https://pyodide.org), and an automated test checks that both give the same result.

```bash
cd web && npm install && npm run dev
```

## Roadmap

- [x] Project setup and engine check in the browser
- [x] World, senses and baselines
- [ ] Neural networks and evolution
- [ ] Browser viewer: replays, charts, a look inside an agent's network
- [ ] Social behaviour and the first experiment: when does cooperation appear?
- [ ] Experiments on competition, group behaviour, path finding and changing resources
- [ ] Reinforcement learning compared with evolution
- [ ] Interactive playground
