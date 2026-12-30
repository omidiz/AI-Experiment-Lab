"""Experiments that compare conditions: many runs, one metric, predictions made in advance.

A study file is a normal experiment file plus

- ``[study]`` with the ``metric`` to compare,
- ``[conditions.<name>.world]`` and ``[conditions.<name>.evolution]`` with what each one changes,
- ``[[predictions]]``: ``condition`` shows ``"more"`` or ``"less"`` of the metric than ``control``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evolab.brains import network_policy
from evolab.config import ExperimentConfig, parse_config
from evolab.evolution import assign_groups, net_energy
from evolab.policies import rollout
from evolab.runner import FIRST_TEST_SEED, load_population, read_config, saved_generations

RESAMPLES = 20_000


@dataclass(frozen=True)
class Prediction:
    condition: str
    control: str
    direction: str  # "more" or "less"


@dataclass(frozen=True)
class Study:
    metric: str
    conditions: dict[str, ExperimentConfig]
    predictions: list[Prediction]


def load_study(path: str | Path) -> Study:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    metric = data.pop("study")["metric"]
    changes = data.pop("conditions")
    predictions = [Prediction(**p) for p in data.pop("predictions")]
    for p in predictions:
        if p.direction not in ("more", "less") or not {p.condition, p.control} <= set(changes):
            raise ValueError(f"bad prediction in {path}: {p}")
    conditions = {}
    for name, change in changes.items():
        merged = {table: dict(values) for table, values in data.items()}
        for table, values in change.items():
            merged.setdefault(table, {}).update(values)
        conditions[name] = parse_config(merged, f"{path}, condition {name}")
    return Study(metric, conditions, predictions)


def measure(run: Path) -> dict[str, float]:
    """Behaviour of the final population in unseen worlds, grouped into families as in training."""
    config = read_config(run)
    population = load_population(run, saved_generations(run)[-1])
    groups = assign_groups(config, np.random.default_rng(0))
    policy = network_policy(population[groups], config.world, config.evolution.hidden)
    seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + config.worlds)
    world = rollout(config.world, seeds, policy)
    return {
        "gift_rate": float(world.gifts.sum() / max(1, world.chances.sum())),
        "chances": float(world.chances.mean()),
        "heavy_eaten": float(world.heavy_eaten.mean()),
        "eaten": float(world.eaten.mean()),
        "net_energy": float(net_energy(world).mean()),
        "survival": float(world.alive.mean()),
    }


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Bootstrap confidence interval of the mean. ``values`` holds one number per run."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, (RESAMPLES, len(values))).mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def summarise(study: Study, rows: dict[str, dict[int, dict[str, float]]]) -> dict:
    """``rows[condition][seed]`` are measurements. Runs with the same seed are compared in pairs."""
    result: dict = {"metric": study.metric, "conditions": {}, "predictions": []}
    for name, runs in rows.items():
        config = study.conditions[name]
        means = {k: float(np.mean([row[k] for row in runs.values()])) for k in runs[min(runs)]}
        values = np.array([row[study.metric] for row in runs.values()])
        result["conditions"][name] = {
            "family": config.evolution.family,
            "relatedness": config.relatedness,
            "seeds": list(runs),
            "values": values.tolist(),
            "interval_95": interval(values),
            "means": means,
        }
    level = 1 - 0.05 / len(study.predictions)  # Bonferroni: all intervals hold together at 95%
    for p in study.predictions:
        seeds = sorted(set(rows[p.condition]) & set(rows[p.control]))
        metric = study.metric
        gap = np.array([rows[p.condition][s][metric] - rows[p.control][s][metric] for s in seeds])
        low, high = interval(gap, level)
        result["predictions"].append(
            {
                "condition": p.condition,
                "control": p.control,
                "direction": p.direction,
                "difference": float(gap.mean()),
                "interval_95": interval(gap),
                "interval_corrected": (low, high),
                "supported": low > 0 if p.direction == "more" else high < 0,
                "opposite": high < 0 if p.direction == "more" else low > 0,
            }
        )
    return result
