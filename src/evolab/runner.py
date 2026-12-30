"""Training runs on disk: progress, resuming, and evaluation on unseen worlds.

A run directory holds ``config.json``, ``history.csv`` (one row per generation) and
``population-NNNN.npy`` files, the genomes at the start of generation NNNN.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from evolab import sensors
from evolab.brains import network_policy
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.evolution import REPRODUCTION, initial_population, live, reproduce, stream
from evolab.policies import BASELINES, rollout
from evolab.replay import input_layout, pack, record

SAVE_EVERY = 10
ALSO_SAVE = (1, 2, 5)  # most of the progress happens early, so keep more of it
# Training worlds are seeded with lists starting with a small purpose number, so these are unseen.
FIRST_TEST_SEED = 1_000_000
TEST_SEEDS = range(FIRST_TEST_SEED, FIRST_TEST_SEED + 20)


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


def read_seed(run: Path) -> int:
    return json.loads((run / "config.json").read_text(encoding="utf-8"))["seed"]


def _claim(run: Path, config: ExperimentConfig, seed: int) -> None:
    """Record the settings, or check that they match. Only the number of generations may change."""
    path = run / "config.json"
    if path.exists():
        old = read_config(run)
        same_length = replace(old.evolution, generations=config.evolution.generations)
        if replace(old, evolution=same_length) != config or read_seed(run) != seed:
            raise ValueError(f"{run} was started with other settings; use another directory")
    settings = {"seed": seed, **asdict(config)}
    run.mkdir(parents=True, exist_ok=True)
    _write(path, lambda handle: handle.write(json.dumps(settings, indent=2).encode()))


def train(
    config: ExperimentConfig,
    seed: int,
    run: Path,
    report: Callable[[dict], None] = lambda row: None,
    save_every: int = SAVE_EVERY,
) -> None:
    """Evolve for ``config.evolution.generations``, continuing from the last saved population."""
    _claim(run, config, seed)
    saved = saved_generations(run)
    start = saved[-1] if saved else 0
    history = [row for row in read_history(run) if row["generation"] < start]
    population = load_population(run, start) if saved else initial_population(config, seed)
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
        if config.world.giving:
            row["gift_rate"] = float(world.gifts.sum() / max(1, world.chances.sum()))
        if config.world.attacking:
            row["attack_rate"] = float(world.attacks.sum() / max(1, world.attack_chances.sum()))
        if config.world.heavy:
            row["heavy_eaten"] = float(world.heavy_eaten.mean())
        history.append(row)
        report(row)
        rng = stream(REPRODUCTION, seed, generation)
        population = reproduce(population, fitness, config.evolution, rng)
        done = generation + 1
        if done % save_every == 0 or done in ALSO_SAVE or done == config.evolution.generations:
            # History first: a saved population then always has its complete history.
            _write_history(run / "history.csv", history)
            _write(
                run / f"population-{done:04d}.npy",
                lambda handle, genomes=population: np.save(handle, genomes),
            )


def test_groups(config: ExperimentConfig) -> np.ndarray:
    """Which genomes live in each test world. The same for every population."""
    rng = np.random.default_rng(0)
    size = config.evolution.population
    return np.stack([rng.choice(size, config.world.agents, replace=False) for _ in TEST_SEEDS])


def evaluate_population(
    config: ExperimentConfig, population: np.ndarray, blind_to: slice | None = None
) -> float:
    """Mean food eaten per agent in the test worlds, by random members of the whole population."""
    policy = network_policy(
        population[test_groups(config)], config.world, config.evolution.hidden, blind_to
    )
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


def export(directory: Path, results: Path, generations: list[int], out: Path) -> dict:
    """Write what the browser viewer shows: replays of the first run and every learning curve.

    Every replay is the first test world, so what is shown was not picked for its looks.
    """
    runs = sorted(directory.glob("seed-*"), key=lambda p: int(p.name.split("-")[1]))
    config = read_config(runs[0])
    out.mkdir(parents=True, exist_ok=True)
    replays = []
    for generation in generations:
        genomes = load_population(runs[0], generation)[test_groups(config)[0]]
        recording = record(config.world, TEST_SEEDS[0], genomes, config.evolution.hidden)
        files = {}
        for part in ("motion", "mind"):
            files[part] = f"{part}-{generation:04d}.bin"
            (out / files[part]).write_bytes(pack(getattr(recording, part)))
        world = recording.world
        replays.append(
            {
                "generation": generation,
                **files,
                "eaten": int(world.eaten.sum()),
                "alive": int(world.alive.sum()),
            }
        )
    tested = json.loads(results.read_text(encoding="utf-8"))
    index = {
        "world": asdict(config.world),
        "hidden": config.evolution.hidden,
        "inputs": input_layout(config.world),
        "world_seed": TEST_SEEDS[0],
        "replayed_run": runs[0].name,
        "replays": replays,
        "history": {
            run.name: [round(row["eaten_mean"], 2) for row in read_history(run)] for run in runs
        },
        "baselines": tested["baselines"],
        "tested": {  # food per agent over all test worlds and runs
            "worlds": len(TEST_SEEDS),
            "runs": len(tested["runs"]),
            **{
                key: float(np.mean([row[key] for row in tested["runs"]]))
                for key in ("first_generation", "last_generation")
            },
        },
    }
    (out / "index.json").write_text(json.dumps(index) + "\n", encoding="utf-8")
    return index
