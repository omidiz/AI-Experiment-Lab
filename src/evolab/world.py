"""The simulated world.

Many independent worlds are stepped together as arrays shaped ``(worlds, agents, ...)``. Each
world owns its random generator, so its history does not depend on which others share the batch.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from evolab import sensors
from evolab.config import WorldConfig

THRUST = 0
TURN = 1
ACTION_SIZE = 2

Seed = int | Sequence[int]


class World:
    def __init__(self, config: WorldConfig, seeds: Sequence[Seed]) -> None:
        self.config = config
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        c = config
        batch = len(self.rngs)
        if batch == 0:
            raise ValueError("at least one seed is needed")
        shape = (batch, c.agents)

        self.position = np.stack([r.uniform(0, c.size, (c.agents, 2)) for r in self.rngs])
        self.heading = np.stack([r.uniform(-np.pi, np.pi, c.agents) for r in self.rngs])
        self.food = np.stack([r.uniform(0, c.size, (c.food, 2)) for r in self.rngs])

        self.time = 0
        self.speed = np.zeros(shape)  # as a fraction of max_speed
        self.energy = np.full(shape, c.start_energy)
        self.alive = np.ones(shape, dtype=bool)

        # Totals since birth. Always: energy == start_energy + gained - spent.
        self.gained = np.zeros(shape)
        self.spent = np.zeros(shape)
        self.eaten = np.zeros(shape, dtype=np.int64)

    def observe(self) -> np.ndarray:
        """Inputs of every agent, ``(B, N, OBS_SIZE)``. Dead agents sense nothing."""
        c = self.config
        obs = np.zeros((*self.energy.shape, sensors.OBS_SIZE))

        delta = sensors.displacement(self.position, self.food, c.size)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        obs[..., sensors.FOOD] = sensors.sector_proximity(delta, distance, self.heading, c.vision)

        delta = sensors.displacement(self.position, self.position, c.size)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        distance[:, np.arange(c.agents), np.arange(c.agents)] = np.inf  # not itself
        distance[np.broadcast_to(~self.alive[:, None, :], distance.shape)] = np.inf
        obs[..., sensors.OTHERS] = sensors.sector_proximity(delta, distance, self.heading, c.vision)

        obs[..., sensors.ENERGY] = np.tanh(self.energy / (2 * c.start_energy))
        obs[..., sensors.SPEED] = self.speed
        obs[~self.alive] = 0.0
        return obs

    def step(self, action: np.ndarray) -> None:
        """Advance one step. ``action`` is ``(B, N, ACTION_SIZE)``.

        Thrust is clipped to [0, 1] and turn to [-1, 1], as fractions of the maximum.
        """
        expected = (*self.energy.shape, ACTION_SIZE)
        if action.shape != expected:
            raise ValueError(f"action has shape {action.shape}, expected {expected}")
        self._move(action)
        self._eat()
        self._pay()
        self.time += 1

    def _move(self, action: np.ndarray) -> None:
        c = self.config
        turn = np.clip(action[..., TURN], -1.0, 1.0) * self.alive
        self.speed = np.clip(action[..., THRUST], 0.0, 1.0) * self.alive
        heading = self.heading + turn * c.max_turn
        self.heading = (heading + np.pi) % (2 * np.pi) - np.pi
        direction = np.stack([np.cos(self.heading), np.sin(self.heading)], axis=-1)
        self.position = (self.position + direction * (self.speed * c.max_speed)[..., None]) % c.size

    def _eat(self) -> None:
        """The closest living agent gets each food item; an agent eats at most one per step."""
        c = self.config
        delta = sensors.displacement(self.position, self.food, c.size)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        distance[~self.alive] = np.inf
        closest_agent = distance.argmin(axis=1)  # (B, F)
        contested = np.arange(c.agents)[None, :, None] != closest_agent[:, None, :]
        distance[contested] = np.inf
        choice = distance.argmin(axis=2)  # (B, N)
        reach = np.take_along_axis(distance, choice[..., None], axis=2)[..., 0]
        eats = reach <= c.eat_radius

        self.eaten += eats
        self.gained += eats * c.food_energy
        self.energy += eats * c.food_energy
        for b in np.flatnonzero(eats.any(axis=1)):
            items = np.sort(choice[b, eats[b]])
            self.food[b, items] = self.rngs[b].uniform(0, c.size, (len(items), 2))

    def _pay(self) -> None:
        c = self.config
        cost = (c.idle_cost + c.move_cost * self.speed**2) * self.alive
        cost = np.minimum(cost, self.energy)  # nobody can spend more than they have
        self.spent += cost
        self.energy -= cost
        self.alive &= self.energy > 0
        self.speed *= self.alive
