"""Hand-written behaviours.

They are yardsticks: anything that claims to have learned must be compared with them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from evolab import sensors
from evolab.config import WorldConfig
from evolab.world import THRUST, TURN, Seed, World

Policy = Callable[[np.ndarray], np.ndarray]


def random_policy(config: WorldConfig, seeds: Sequence[int]) -> Policy:
    """Uniformly random actions. One generator per world, separate from the world's own."""
    rngs = [np.random.default_rng([seed, 1]) for seed in seeds]
    low = [0.0] + [-1.0] * (config.outputs - 1)

    def act(obs: np.ndarray) -> np.ndarray:
        n = obs.shape[1]
        return np.stack([r.uniform(low, 1.0, (n, config.outputs)) for r in rngs])

    return act


def straight_policy(config: WorldConfig, seeds: Sequence[int]) -> Policy:
    """Blind, full speed ahead. Covers more ground than random, so it is the harder yardstick."""

    def act(obs: np.ndarray) -> np.ndarray:
        action = np.zeros((*obs.shape[:2], config.outputs))
        action[..., THRUST] = 1.0
        return action

    return act


def greedy_policy(config: WorldConfig, seeds: Sequence[int]) -> Policy:
    """Turn towards the sector with the closest food; go straight if none is visible."""

    def act(obs: np.ndarray) -> np.ndarray:
        food = obs[..., sensors.FOOD]
        sector = food.argmax(axis=-1)
        angle = sector * sensors.SECTOR_WIDTH
        angle = np.where(angle > np.pi, angle - 2 * np.pi, angle)
        action = np.zeros((*obs.shape[:2], config.outputs))
        action[..., THRUST] = 1.0
        action[..., TURN] = np.where(food.max(axis=-1) > 0, angle / max(config.max_turn, 1e-9), 0.0)
        return action

    return act


BASELINES: dict[str, Callable[[WorldConfig, Sequence[int]], Policy]] = {
    "random": random_policy,
    "straight": straight_policy,
    "greedy": greedy_policy,
}


def rollout(
    config: WorldConfig,
    seeds: Sequence[Seed],
    policy: Policy,
    watch: Callable[[World], None] | None = None,
) -> World:
    """Run one lifetime and return the final world. ``watch`` sees the world after each step."""
    world = World(config, seeds)
    for _ in range(config.steps):
        world.step(policy(world.observe()))
        if watch is not None:
            watch(world)
    return world
