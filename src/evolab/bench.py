"""Speed measurement plus a fingerprint of the final state.

The browser runs this same function; the fingerprints must match those of native Python.
"""

from __future__ import annotations

import time

import numpy as np

from evolab.brains import genome_size, network_policy
from evolab.config import WorldConfig
from evolab.policies import greedy_policy
from evolab.world import World


def bench(steps: int = 300, agents: int = 32, worlds: int = 1, policy: str = "network") -> dict:
    config = WorldConfig(agents=agents)
    if policy == "social":  # a network again, in a world with every rule switched on
        config = WorldConfig(agents=agents, heavy=20, giving=True, gift_radius=10.0)
    seeds = range(worlds)
    world = World(config, seeds)
    if policy in ("network", "social"):
        hidden = 16
        shape = (worlds, agents, genome_size(config, hidden))
        act = network_policy(np.random.default_rng(0).normal(0.0, 0.5, shape), config, hidden)
    elif policy == "greedy":
        act = greedy_policy(config, seeds)
    else:
        raise ValueError(f"unknown policy {policy!r}")
    start = time.perf_counter()
    for _ in range(steps):
        world.step(act(world.observe()))
    elapsed = time.perf_counter() - start
    return {
        "policy": policy,
        "numpy": np.__version__,
        "steps": steps,
        "agents": agents,
        "worlds": worlds,
        "steps_per_second": steps / elapsed,
        "eaten": world.eaten.ravel().tolist(),
        "gifts": world.gifts.ravel().tolist(),
        "heavy_eaten": world.heavy_eaten.tolist(),
        "position": world.position.ravel().tolist(),
        "energy": world.energy.ravel().tolist(),
    }
