"""Experiment settings, loaded from TOML files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class WorldConfig:
    """Rules of the world. Distances are in world units, times in steps."""

    size: float = 100.0  # side of the square world; opposite edges are joined
    agents: int = 32
    food: int = 40
    steps: int = 1000  # length of one lifetime

    food_energy: float = 1.0
    eat_radius: float = 1.5
    vision: float = 20.0

    max_speed: float = 1.0  # per step
    max_turn: float = 0.5  # radians per step

    start_energy: float = 5.0
    idle_cost: float = 0.005  # per step, always
    move_cost: float = 0.01  # per step at full speed, grows with speed squared

    def __post_init__(self) -> None:
        for name in ("size", "agents", "food", "steps", "eat_radius", "vision", "start_energy"):
            if getattr(self, name) <= 0:
                raise ValueError(f"world.{name} must be positive")
        for name in ("food_energy", "max_speed", "max_turn", "idle_cost", "move_cost"):
            if getattr(self, name) < 0:
                raise ValueError(f"world.{name} must not be negative")
        if self.vision > self.size / 2:
            raise ValueError("world.vision must not exceed half of world.size")


@dataclass(frozen=True)
class EvolutionConfig:
    """How the population of neural networks changes from one generation to the next."""

    population: int = 128  # must fill whole worlds
    generations: int = 200
    hidden: int = 16  # neurons in the hidden layer
    init_sigma: float = 0.5  # spread of the random weights of generation 0
    mutation_sigma: float = 0.1
    tournament: int = 3  # larger means stronger selection
    elites: int = 4  # best genomes copied unchanged

    def __post_init__(self) -> None:
        for name in ("population", "generations", "hidden", "init_sigma", "tournament"):
            if getattr(self, name) <= 0:
                raise ValueError(f"evolution.{name} must be positive")
        if self.mutation_sigma < 0:
            raise ValueError("evolution.mutation_sigma must not be negative")
        if not 0 <= self.elites < self.population:
            raise ValueError("evolution.elites must be between 0 and the population size")


@dataclass(frozen=True)
class ExperimentConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    def __post_init__(self) -> None:
        if self.evolution.population % self.world.agents:
            raise ValueError("evolution.population must be a multiple of world.agents")

    @property
    def worlds(self) -> int:
        """Worlds needed to give every genome one life."""
        return self.evolution.population // self.world.agents


TABLES = {"world": WorldConfig, "evolution": EvolutionConfig}


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a TOML file. Unknown tables and keys are errors, so typos surface."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown_tables = set(data) - set(TABLES)
    if unknown_tables:
        raise ValueError(f"unknown tables in {path}: {sorted(unknown_tables)}")
    parts = {}
    for name, cls in TABLES.items():
        table = data.get(name, {})
        unknown = set(table) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown keys in [{name}] of {path}: {sorted(unknown)}")
        parts[name] = cls(**table)
    return ExperimentConfig(**parts)
