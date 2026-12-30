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
GIVE = 2  # only in worlds with giving; any positive value means yes
ATTACK = -1  # likewise, only in worlds with attacking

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

        if c.heavy:
            self.heavy = np.stack([r.uniform(0, c.size, (c.heavy, 2)) for r in self.rngs])

        self.time = 0
        self.speed = np.zeros(shape)  # as a fraction of max_speed
        self.energy = np.full(shape, float(c.start_energy))
        self.alive = np.ones(shape, dtype=bool)

        # Totals since birth. Always: energy == start_energy + gained - spent.
        self.gained = np.zeros(shape)
        self.spent = np.zeros(shape)
        self.eaten = np.zeros(shape, dtype=np.int64)  # ordinary food
        self.heavy_eaten = np.zeros(batch, dtype=np.int64)  # items, however many shared them
        # Steps with somebody close enough to give to, and to attack.
        self.chances = np.zeros(shape, dtype=np.int64)
        self.attack_chances = np.zeros(shape, dtype=np.int64)
        self.gifts = np.zeros(shape, dtype=np.int64)
        self.receiver = np.full(shape, -1)  # whom each agent gave to in the last step, or -1
        self.attacks = np.zeros(shape, dtype=np.int64)
        self.victim = np.full(shape, -1)  # whom each agent attacked in the last step, or -1

    def observe(self) -> np.ndarray:
        """Inputs of every agent, ``(B, N, config.inputs)``. Dead agents sense nothing."""
        c = self.config
        obs = np.zeros((*self.energy.shape, c.inputs))

        delta = sensors.displacement(self.position, self.food, c.size)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        obs[..., sensors.FOOD] = sensors.sector_proximity(delta, distance, self.heading, c.vision)

        if c.see_others:
            delta, distance = self.to_others()
            obs[..., sensors.OTHERS] = sensors.sector_proximity(
                delta, distance, self.heading, c.vision
            )

        if c.heavy:
            delta = sensors.displacement(self.position, self.heavy, c.size)
            distance = np.hypot(delta[..., 0], delta[..., 1])
            obs[..., sensors.HEAVY] = sensors.sector_proximity(
                delta, distance, self.heading, c.vision
            )

        obs[..., sensors.ENERGY] = np.tanh(self.energy / (2 * c.start_energy))
        obs[..., sensors.SPEED] = self.speed
        obs[~self.alive] = 0.0
        return obs

    def to_others(self) -> tuple[np.ndarray, np.ndarray]:
        """Vectors and distances between agents ``(B, N, N)``, infinite to oneself and the dead."""
        c = self.config
        delta = sensors.displacement(self.position, self.position, c.size)
        distance = np.hypot(delta[..., 0], delta[..., 1])
        distance[:, np.arange(c.agents), np.arange(c.agents)] = np.inf
        distance[np.broadcast_to(~self.alive[:, None, :], distance.shape)] = np.inf
        return delta, distance

    def _closest_other(self, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """The closest living agent to each one, and whether a living agent has it in reach."""
        _, distance = self.to_others()
        closest = distance.argmin(axis=2)
        reach = np.take_along_axis(distance, closest[..., None], axis=2)[..., 0]
        return closest, self.alive & (reach <= radius)

    def step(self, action: np.ndarray) -> None:
        """Advance one step. ``action`` is ``(B, N, config.outputs)``.

        Thrust is clipped to [0, 1] and turn to [-1, 1], as fractions of the maximum.
        """
        expected = (*self.energy.shape, self.config.outputs)
        if action.shape != expected:
            raise ValueError(f"action has shape {action.shape}, expected {expected}")
        if self.config.attacking:
            action = self._attack(action)
        self._move(action)
        self._eat()
        if self.config.heavy:
            self._eat_heavy()
        if self.config.giving:
            self._give(action[..., GIVE] > 0)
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

    def _eat_heavy(self) -> None:
        c = self.config
        delta = sensors.displacement(self.position, self.heavy, c.size)
        near = np.hypot(delta[..., 0], delta[..., 1]) <= c.heavy_radius  # (B, N, H)
        near &= self.alive[..., None]
        company = near.sum(axis=1)  # (B, H)
        eaten = company >= 2
        share = np.where(eaten, c.heavy_energy / np.maximum(company, 1), 0.0)
        gain = (near * share[:, None, :]).sum(axis=2)
        self.gained += gain
        self.energy += gain
        self.heavy_eaten += eaten.sum(axis=1)
        for b in np.flatnonzero(eaten.any(axis=1)):
            items = np.flatnonzero(eaten[b])
            self.heavy[b, items] = self.rngs[b].uniform(0, c.size, (len(items), 2))

    def _give(self, willing: np.ndarray) -> None:
        """All gifts of a step happen at once, so the order of the agents does not matter."""
        c = self.config
        closest, chance = self._closest_other(c.gift_radius)
        gives = chance & willing
        amount = np.where(gives, np.minimum(c.gift_cost, self.energy), 0.0)
        received = np.zeros_like(amount)
        worlds = np.arange(len(amount))[:, None]
        np.add.at(received, (worlds, closest), amount * c.gift_worth)

        self.spent += amount
        self.gained += received
        self.energy += received - amount
        self.chances += chance
        self.gifts += gives
        self.receiver = np.where(gives, closest, -1)

    def _attack(self, action: np.ndarray) -> np.ndarray:
        """Take energy from the closest other agent. Returns the actions with attackers at rest.

        All attacks of a step happen at once. Whoever is attacked by several loses more, up to all
        they have, and the attackers share it equally.
        """
        c = self.config
        closest, chance = self._closest_other(c.attack_radius)
        attacks = chance & (action[..., ATTACK] > 0)
        worlds = np.arange(len(attacks))[:, None]
        attackers = np.zeros_like(self.energy)
        np.add.at(attackers, (worlds, closest), attacks)
        lost = np.minimum(attackers * c.attack_take, self.energy)
        taken = np.where(attacks, (lost / np.maximum(attackers, 1))[worlds, closest], 0.0)

        self.spent += lost
        self.gained += taken
        self.energy += taken - lost
        self.attack_chances += chance
        self.attacks += attacks
        self.victim = np.where(attacks, closest, -1)
        if c.attack_take > 0:
            action = action.copy()
            action[..., THRUST][attacks] = 0.0
        return action

    def _pay(self) -> None:
        c = self.config
        cost = (c.idle_cost + c.move_cost * self.speed**2) * self.alive
        cost = np.minimum(cost, self.energy)  # nobody can spend more than they have
        self.spent += cost
        self.energy -= cost
        self.alive &= self.energy > 0
        self.speed *= self.alive
