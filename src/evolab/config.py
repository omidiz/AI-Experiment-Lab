"""Experiment settings, loaded from TOML files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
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


def load_config(path: str | Path) -> WorldConfig:
    """Read the ``[world]`` table of a TOML file. Unknown keys are errors, so typos surface."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown_tables = set(data) - {"world"}
    if unknown_tables:
        raise ValueError(f"unknown tables in {path}: {sorted(unknown_tables)}")
    table = data.get("world", {})
    unknown = set(table) - {f.name for f in fields(WorldConfig)}
    if unknown:
        raise ValueError(f"unknown keys in [world] of {path}: {sorted(unknown)}")
    return WorldConfig(**table)
