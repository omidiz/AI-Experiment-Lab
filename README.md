# AI Experiment Lab

A small 2D world whose inhabitants sense, move, eat and evolve. The aim is to answer questions such as
*does cooperation appear on its own?* with controlled, repeatable experiments, and to let anyone watch
the result in a browser.

![Two slides under a microscope: random networks wander on the left, their descendants 200 generations later collect food on the right](docs/viewer.gif)

**[Watch it in the browser](https://omidiz.github.io/AI-Experiment-Lab/)**

Four results so far, each from repeated runs with the success criteria fixed in advance:

- Small neural networks [evolve to find food by sight](#result-evolution-discovers-foraging).
- [Giving evolves only among close family](#result-giving-takes-family-eating-together-does-not), on
  the side of the line that Hamilton's rule predicts. Eating together evolves among strangers too.
- [Plenty of food makes them peaceful](#result-plenty-makes-them-peaceful). That scarcity makes them
  aggressive could not be shown.
- [Seeing others drives them apart](#result-seeing-others-drives-them-apart), even where company pays.
  We had predicted the opposite.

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

## Result: evolution discovers foraging

Each agent is driven by its own neural network with 16 hidden neurons (338 weights). Nobody tells it
what food is. The networks that gain the most energy are copied with small random changes, for 200
generations of 128.

Food eaten per agent in 20 worlds never used in training, for five independent runs:

| Run | Generation 0 | Generation 200 | Generation 200, blind to food | Generation 200, blind to others |
|---|---|---|---|---|
| seed 0 | 5.03 | **68.73** | 2.49 | 54.52 |
| seed 1 | 4.32 | **69.88** | 1.95 | 54.02 |
| seed 2 | 4.35 | **69.34** | 6.92 | 54.45 |
| seed 3 | 5.14 | **70.31** | 6.22 | 55.81 |
| seed 4 | 3.42 | **69.96** | 2.79 | 55.18 |

In the same worlds `random` gets 5.77, `straight` 10.66 and `greedy` 38.80.

- The success criteria were fixed before these runs, in
  [`experiments/foraging.toml`](experiments/foraging.toml): beat generation 0, reach 1.5 times
  `straight`, and lose at least half without the food sensors. All five runs meet all three.
- *Exploratory, not planned in advance:* without sight of the other agents they eat about a fifth
  less, so they do use that information. How they use it is still open.
- They also beat `greedy` clearly. That says as much about how simple `greedy` is as about them; it
  is a yardstick, not the best possible forager.

Repeat it (about 3 minutes on 4 cores):

```bash
uv run evolab train experiments/foraging.toml --seeds 0-4 --jobs 5
```

```bash
uv run evolab evaluate runs/foraging --jobs 4
```

An interrupted `train` continues where it stopped and ends with the same result.

## Result: giving takes family, eating together does not

"Cooperation" is two different things, so there are two experiments. Each has 20 independent runs per
condition, 150 generations of 64 networks, in worlds of 8 agents. The predictions were committed before
the runs, in [`giving.toml`](experiments/giving.toml) and [`heavy.toml`](experiments/heavy.toml).

**Giving.** An agent can give energy to the closest other one. The giver loses *c* and the receiver
gains 3*c*. Worlds are made of families with identical networks, and nobody can tell who is family.
Hamilton's rule predicts giving where relatedness is above 1/3.

| Family size | Relatedness | Predicted | Chances to give that were used (95% interval) |
|---|---|---|---|
| 1, strangers | 0 | less than control | **4%** (3 to 6%) |
| 2 | 0.14 | less than control | **6%** (4 to 9%) |
| 4 | 0.43 | more than control | **80%** (67 to 90%) |
| 8, clones | 1 | more than control | **99%** (98.6 to 99.3%) |
| Control: gifts without cost or effect | | | 46% (32 to 61%) |

**Heavy food.** It is eaten only when at least two agents are close to it, who share it. Both gain at
once, so it should not take family.

| Heavy food eaten per world | Worth nothing (control) | Worth 4 |
|---|---|---|
| Strangers | 4.0 (3.5 to 4.4) | **11.5** (9.4 to 13.8) |
| Clones | 2.7 (2.4 to 3.1) | **71.1** (68.2 to 73.5) |

- All six predictions hold: every interval of the paired difference to the control, corrected for the
  number of predictions, lies on the predicted side.
- The rule describes the average, not every run: in 2 of the 20 runs with families of 4, giving died
  out.
- *Not predicted:* clones eat 60 more heavy items per world than strangers (56 to 63). Strangers stop
  improving after about 25 generations. Why is open, but clones do not need to
  [see each other](#result-seeing-others-drives-them-apart) for it.
- That a gift is worth three times its cost is an assumption of the model. With another ratio the rule
  puts the line elsewhere, which was not tested.

Repeat it (about 85 minutes on 4 cores):

```bash
uv run evolab study experiments/giving.toml --seeds 0-19 --jobs 4 --save experiments/results/giving.json
```

```bash
uv run evolab study experiments/heavy.toml --seeds 0-19 --jobs 4 --save experiments/results/heavy.json
```

## Result: plenty makes them peaceful

An agent can take 0.05 energy per step from the closest other one, but stands still while it does. The
price of an attack is therefore the food missed in that time: 0.03 per step with 3 food items in the
world, 0.14 with 30. The design is the same as above, and the predictions are in
[`competition.toml`](experiments/competition.toml).

| World | Predicted | Chances to attack that were used (95% interval) |
|---|---|---|
| 3 food items | more than its control: **not shown** | **64%** (59 to 67%) |
| 3 food items, clones | less than control: held | **10%** (6 to 15%) |
| 10 food items | no prediction | **7%** (4 to 11%) |
| 30 food items | less than its control, and less than with 3: both held | **2%** (1 to 3%) |
| Control: inert attacks, 3 food items | | 67% (52 to 81%) |
| Control: inert attacks, 30 food items | | 54% (42 to 65%) |

- Attacks without effect are ignored by evolution, so their rate drifts: single runs end anywhere from
  6% to 99%. Real attacks with little food are not more common than that (difference −3 points, −23 to
  +18), so the result is that plenty stops attacks, not that scarcity creates them.
- *Not predicted:* with little food, agents that can rob eat 9% less than those with inert attacks.
  Clones gain 22% more energy than strangers. Inequality barely differs between real and inert attacks,
  and practically nobody starves.
- That an attacker stands still is an assumption of the model, chosen because it gives attacks a price
  that depends on the food around.

## Result: seeing others drives them apart

Agents around the same food look like a group without being one. The control is therefore a population
that evolved in the same kind of world without sensing other agents. All live in families of 8 clones;
heavy food, which takes two to eat, makes company valuable. The predictions are in
[`groups.toml`](experiments/groups.toml).

| Distance to the closest other agent | Blind to others (control) | Seeing others | Predicted |
|---|---|---|---|
| Heavy food worth 4: company pays | 5.3 (5.2 to 5.3) | **6.5** (6.4 to 6.6) | closer: **the opposite happened** |
| Heavy food worth nothing | 6.8 (6.7 to 6.9) | **9.5** (9.4 to 9.6) | further apart: held |

Agents placed at random would be 9.0 apart.

- Where company pays they do stay close, but they do not need to see each other for it. Our reading,
  not tested: clones react alike to the same food and meet there.
- *Not predicted:* the blind eat as much heavy food as those who see (72 and 71 per world). Where
  company is useless, seeing others brings 30% more normal food.
- *Not predicted:* strangers, who see each other, are 8.1 apart with valuable heavy food and eat 11.5
  of it. Whatever clones do better, it is not watching each other.
- The runs that see others are those of `heavy.toml`, measured anew.

Repeat both (about two hours on 4 cores):

```bash
uv run evolab study experiments/competition.toml --seeds 0-19 --jobs 4 --save experiments/results/competition.json
```

```bash
uv run evolab study experiments/groups.toml --seeds 0-19 --jobs 4 --save experiments/results/groups.json
```

## Watch it

The [published page](https://omidiz.github.io/AI-Experiment-Lab/) needs nothing installed. To run it on
your own machine you need [Node.js](https://nodejs.org) 22 or newer. The recordings are part of the
repository, so no training is needed.

```bash
cd web && npm install && npm run dev
```

Two worlds with the same start play side by side: random networks on the left, a generation of your
choice on the right. Select a creature to see what it senses and how its network decides. What is
shown is the first test world, not the best one. The pages *Cooperation*, *Competition* and
*Groups* do the same for pairs of conditions.

![Learning curves, and the senses and network of one creature](docs/viewer.png)

To rebuild the recordings from your own runs:

```bash
uv run evolab export runs/foraging --results experiments/results/foraging.json
```

```bash
uv run evolab export-study runs/giving --show family_1,family_2,family_4,family_8 --results experiments/results/giving.json experiments/results/heavy.json --out web/public/data/cooperation
```

```bash
uv run evolab export-study runs/competition --show scarce,medium,plenty,scarce_clones --results experiments/results/competition.json --out web/public/data/competition
```

```bash
uv run evolab export-study runs/groups --show valuable_blind,valuable_seeing --results experiments/results/groups.json --out web/public/data/groups
```

## The world

- A square with joined edges. Food regrows at a random place as soon as it is eaten.
- Living and moving cost energy. An agent whose energy reaches zero dies.
- Each agent sees 8 directions around itself: the closest food and the closest other agent in each,
  plus its own energy and speed.
- It controls two things: how fast to go and how much to turn. In some experiments it also decides
  whether to give energy to the closest other agent, or to stand still and take some from it.
- If several agents reach the same food, the closest one gets it.

The same seed always gives the same history. All settings are in
[`src/evolab/config.py`](src/evolab/config.py), and files in `experiments/` override them.

## One engine, two places

The engine is plain Python and NumPy. The browser runs the same source through
[Pyodide](https://pyodide.org) on the page `check.html`, and an automated test checks that both give
the same result. The main page plays recordings instead, so it starts at once.

## Roadmap

- [x] Project setup and engine check in the browser
- [x] World, senses and baselines
- [x] Neural networks and evolution
- [x] Browser viewer: replays, charts, a look inside an agent's network
- [x] Social behaviour and the first experiment: when does cooperation appear?
- [x] Experiments on competition with attacks and on group behaviour
- [ ] Experiments on path finding and changing resources
- [ ] Reinforcement learning compared with evolution
- [ ] Interactive playground

## Licence

[MIT](LICENSE)
