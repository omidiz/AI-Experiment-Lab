"""Training runs on disk: progress, resuming, and evaluation on unseen worlds.

A run directory holds ``config.json``, ``history.csv`` (one row per generation) and
``population-NNNN.npy`` files, the genomes at the start of generation NNNN.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evolab import sensors
from evolab.brains import network_policy
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.evolution import REPRODUCTION, initial_population, live, reproduce, stream
from evolab.policies import BASELINES, rollout

SAVE_EVERY = 10
# Training worlds are seeded with lists starting with a small purpose number, so these are unseen.
TEST_SEEDS = range(1_000_000, 1_000_020)


def _write(path: Path, save: Callable) -> None:
    """Write through a temporary file, so that an interruption never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        save(handle)
    os.replace(temporary, path)


def _write_history(path: Path, rows: list[dict]) -> None:
    lines = [",".join(rows[0])] + [",".join(map(repr, row.values())) for row in rows]
    _write(path, lambda handle: handle.write(("\n".join(lines) + "\n").encode()))


def read_history(run: Path) -> list[dict]:
    path = run / "history.csv"
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return [
            {k: int(v) if k == "generation" else float(v) for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


def saved_generations(run: Path) -> list[int]:
    return sorted(int(p.stem.split("-")[1]) for p in run.glob("population-*.npy"))


def load_population(run: Path, generation: int) -> np.ndarray:
    return np.load(run / f"population-{generation:04d}.npy")


def read_config(run: Path) -> ExperimentConfig:
    data = json.loads((run / "config.json").read_text(encoding="utf-8"))
    return ExperimentConfig(WorldConfig(**data["world"]), EvolutionConfig(**data["evolution"]))


def _claim(run: Path, config: ExperimentConfig, seed: int) -> None:
    """Record the settings, or check that they match. Only the number of generations may change."""
    settings = {"seed": seed, **asdict(config)}
    path = run / "config.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old["evolution"]["generations"] = config.evolution.generations
        if old != settings:
            raise ValueError(f"{run} was started with other settings; use another directory")
    run.mkdir(parents=True, exist_ok=True)
    _write(path, lambda handle: handle.write(json.dumps(settings, indent=2).encode()))


def train(
    config: ExperimentConfig,
    seed: int,
    run: Path,
    report: Callable[[dict], None] = lambda row: None,
) -> None:
    """Evolve for ``config.evolution.generations``, continuing from the last saved population."""
    _claim(run, config, seed)
    saved = saved_generations(run)
    start = saved[-1] if saved else 0
    history = [row for row in read_history(run) if row["generation"] < start]
    population = (
        load_population(run, start) if saved else initial_population(config.evolution, seed)
    )
    if not saved:
        _write(run / "population-0000.npy", lambda handle: np.save(handle, population))

    for generation in range(start, config.evolution.generations):
        fitness, world = live(config, population, seed, generation)
        row = {
            "generation": generation,
            "fitness_mean": float(fitness.mean()),
            "fitness_best": float(fitness.max()),
            "eaten_mean": float(world.eaten.mean()),
            "survival": float(world.alive.mean()),
            "diversity": float(population.std(axis=0).mean()),
        }
        history.append(row)
        report(row)
        rng = stream(REPRODUCTION, seed, generation)
        population = reproduce(population, fitness, config.evolution, rng)
        done = generation + 1
        if done % SAVE_EVERY == 0 or done == config.evolution.generations:
            # History first: a saved population then always has its complete history.
            _write_history(run / "history.csv", history)
            _write(
                run / f"population-{done:04d}.npy",
                lambda handle, genomes=population: np.save(handle, genomes),
            )


def evaluate_population(
    config: ExperimentConfig, population: np.ndarray, blind_to: slice | None = None
) -> float:
    """Mean food eaten per agent in the test worlds, by random members of the whole population."""
    rng = np.random.default_rng(0)
    groups = np.stack(
        [rng.choice(len(population), config.world.agents, replace=False) for _ in TEST_SEEDS]
    )
    policy = network_policy(population[groups], config.evolution.hidden, blind_to)
    return float(rollout(config.world, TEST_SEEDS, policy).eaten.mean())


def evaluate_baseline(config: ExperimentConfig, name: str) -> float:
    policy = BASELINES[name](config.world, TEST_SEEDS)
    return float(rollout(config.world, TEST_SEEDS, policy).eaten.mean())


def evaluate_run(run: Path) -> dict:
    config = read_config(run)
    last = saved_generations(run)[-1]
    final = load_population(run, last)
    return {
        "run": run.name,
        "generations": last,
        "first_generation": evaluate_population(config, load_population(run, 0)),
        "last_generation": evaluate_population(config, final),
        "last_generation_blind_to_food": evaluate_population(config, final, sensors.FOOD),
        "last_generation_blind_to_others": evaluate_population(config, final, sensors.OTHERS),
    }
