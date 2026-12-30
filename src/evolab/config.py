"""Experiment settings, loaded from TOML files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from evolab import sensors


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

    # Heavy food is eaten only when two or more agents are close to it, who share its energy.
    heavy: int = 0  # number of items; 0 also removes the sense for it
    heavy_energy: float = 4.0
    heavy_radius: float = 3.0

    # An agent may give energy to the closest other one. The receiver gets ``gift_worth`` times what
    # the giver loses: an assumption of the model, as when the hungry value food more than the fed.
    giving: bool = False
    gift_cost: float = 0.02  # 0 makes gifts inert
    gift_worth: float = 3.0
    gift_radius: float = 5.0

    # An agent may take energy from the closest other one, but stands still while it does: the price
    # of attacking is the food it could have gathered in that time.
    attacking: bool = False
    attack_take: float = 0.05  # per step; 0 makes attacks inert: they take nothing and stop nobody
    attack_radius: float = 5.0

    see_others: bool = True  # without it, the senses for other agents stay silent

    def __post_init__(self) -> None:
        for name in (
            "size",
            "agents",
            "food",
            "steps",
            "eat_radius",
            "vision",
            "start_energy",
            "heavy_radius",
            "gift_radius",
            "attack_radius",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"world.{name} must be positive")
        for name in (
            "food_energy",
            "max_speed",
            "max_turn",
            "idle_cost",
            "move_cost",
            "heavy",
            "heavy_energy",
            "gift_cost",
            "gift_worth",
            "attack_take",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"world.{name} must not be negative")
        if self.vision > self.size / 2:
            raise ValueError("world.vision must not exceed half of world.size")

    @property
    def inputs(self) -> int:
        """Number of senses."""
        return sensors.HEAVY.stop if self.heavy else sensors.SPEED + 1

    @property
    def outputs(self) -> int:
        """Number of decisions: speed, turn and, if possible, giving and attacking."""
        return 2 + self.giving + self.attacking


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
    lives: int = 1  # lives per genome and generation; its fitness is their mean
    family: int = 1  # how many copies of a genome share a world

    def __post_init__(self) -> None:
        for name in (
            "population",
            "generations",
            "hidden",
            "init_sigma",
            "tournament",
            "lives",
            "family",
        ):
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
        e, agents = self.evolution, self.world.agents
        if e.lives % e.family or agents % e.family:
            raise ValueError("evolution.family must divide evolution.lives and world.agents")
        if e.population * e.family % agents:
            raise ValueError("evolution.population times family must fill whole worlds")

    @property
    def worlds(self) -> int:
        """Worlds needed for all lives of one generation."""
        return self.evolution.population * self.evolution.lives // self.world.agents

    @property
    def relatedness(self) -> float:
        """Chance that another agent of the same world has the same genome."""
        return (self.evolution.family - 1) / (self.world.agents - 1)


TABLES = {"world": WorldConfig, "evolution": EvolutionConfig}


def parse_config(data: dict, source: object) -> ExperimentConfig:
    """Unknown tables and keys are errors, so typos surface."""
    unknown_tables = set(data) - set(TABLES)
    if unknown_tables:
        raise ValueError(f"unknown tables in {source}: {sorted(unknown_tables)}")
    parts = {}
    for name, cls in TABLES.items():
        table = data.get(name, {})
        unknown = set(table) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown keys in [{name}] of {source}: {sorted(unknown)}")
        parts[name] = cls(**table)
    return ExperimentConfig(**parts)


def load_config(path: str | Path) -> ExperimentConfig:
    return parse_config(tomllib.loads(Path(path).read_text(encoding="utf-8")), path)
