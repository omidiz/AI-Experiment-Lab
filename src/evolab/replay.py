"""Recordings of one world for the browser viewer.

A file is gzip data holding: the length of a JSON header (uint32), the header, then the arrays the
header lists. Everything is little-endian. Integer arrays are stored as differences along their
last axis, low bytes before high bytes, because that compresses far better.

``motion`` files hold what is needed to draw the world. ``mind`` files hold what each agent sensed
and its network, from which the viewer recomputes the neurons.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass

import numpy as np

from evolab import sensors
from evolab.brains import network_policy
from evolab.config import WorldConfig
from evolab.world import Seed, World

FULL = 1 << 16  # positions and headings wrap around, exactly like 16-bit integers


@dataclass
class Recording:
    """Frame 0 is the start; frame ``t`` is the state after ``t`` steps."""

    motion: dict[str, np.ndarray]
    mind: dict[str, np.ndarray]
    world: World


def record(config: WorldConfig, seed: Seed, genomes: np.ndarray, hidden: int) -> Recording:
    """Live one life with ``genomes`` ``(N, genome_size)`` and keep every step."""
    world = World(config, [seed])
    policy = network_policy(genomes[None], config, hidden)
    first_food = world.food[0].copy()
    position, heading, energy, senses = [], [], [], []
    meals: list[tuple[int, int]] = []  # step, agent
    regrown: list[tuple[int, int, float, float]] = []  # step, food item, x, y
    first_heavy = world.heavy[0].copy() if config.heavy else None
    heavy_regrown: list[tuple[int, int, float, float]] = []
    gifts: list[tuple[int, int, int]] = []  # step, giver, receiver
    attacks: list[tuple[int, int, int]] = []  # step, attacker, victim

    def keep() -> np.ndarray:
        obs = world.observe()
        position.append(world.position[0].copy())
        heading.append(world.heading[0].copy())
        energy.append(world.energy[0].copy())
        senses.append(obs[0])
        return obs

    for step in range(1, config.steps + 1):
        obs = keep()
        eaten, food = world.eaten[0].copy(), world.food[0].copy()
        heavy = world.heavy[0].copy() if config.heavy else None
        world.step(policy(obs))
        meals += [(step, agent) for agent in np.flatnonzero(world.eaten[0] != eaten)]
        for item in np.flatnonzero((world.food[0] != food).any(axis=1)):
            regrown.append((step, item, *world.food[0, item]))
        if config.heavy:
            for item in np.flatnonzero((world.heavy[0] != heavy).any(axis=1)):
                heavy_regrown.append((step, item, *world.heavy[0, item]))
        if config.giving:
            givers = np.flatnonzero(world.receiver[0] >= 0)
            gifts += [(step, giver, world.receiver[0, giver]) for giver in givers]
        if config.attacking:
            attackers = np.flatnonzero(world.victim[0] >= 0)
            attacks += [(step, attacker, world.victim[0, attacker]) for attacker in attackers]
    keep()

    def wrapped(values: np.ndarray, full_range: float) -> np.ndarray:
        return (np.round(values / full_range * FULL).astype(np.int64) % FULL).astype("<u2")

    def regrowth(events: list) -> np.ndarray:  # step, item, x, y
        table = np.array(events).reshape(-1, 4)
        numbers = table[:, :2].astype("<u2")
        return np.concatenate([numbers, wrapped(table[:, 2:], config.size)], axis=1).T

    motion = {
        "position": wrapped(np.array(position), config.size).transpose(1, 2, 0),  # (N, 2, frames)
        "heading": wrapped(np.array(heading), 2 * np.pi).T,  # (N, frames)
        # In hundredths, rounded up so that only the dead have 0.
        "energy": np.ceil(np.array(energy) * 100).clip(0, FULL - 1).astype("<u2").T,
        "first_food": wrapped(first_food, config.size),  # (F, 2)
        "meals": np.array(meals).reshape(-1, 2).T.astype("<u2"),  # step, agent
        "regrown": regrowth(regrown),
    }
    if config.heavy:
        motion["first_heavy"] = wrapped(first_heavy, config.size)
        motion["heavy_regrown"] = regrowth(heavy_regrown)
    if config.giving:
        motion["gifts"] = np.array(gifts).reshape(-1, 3).T.astype("<u2")
    if config.attacking:
        motion["attacks"] = np.array(attacks).reshape(-1, 3).T.astype("<u2")
    mind = {
        # Every sense lies between 0 and 1. (N, inputs, frames)
        "senses": np.round(np.array(senses) * 255).astype("u1").transpose(1, 2, 0),
        "genomes": genomes.astype("<f4"),
    }
    return Recording(motion, mind, world)


def input_layout(config: WorldConfig) -> dict:
    """Where each sense sits in the network input, so the viewer need not repeat it."""
    return {
        "sectors": sensors.SECTORS,
        "food": sensors.FOOD.start,
        "others": sensors.OTHERS.start,
        "energy": sensors.ENERGY,
        "speed": sensors.SPEED,
        "heavy": sensors.HEAVY.start if config.heavy else None,
        "size": config.inputs,
        "outputs": config.outputs,
        "give": 2 if config.giving else None,
        "attack": config.outputs - 1 if config.attacking else None,
    }


def pack(arrays: dict[str, np.ndarray]) -> bytes:
    header, blocks = [], []
    for name, array in arrays.items():
        header.append({"name": name, "type": array.dtype.str.lstrip("<|"), "shape": array.shape})
        if array.dtype.kind == "u":
            change = np.diff(array, axis=-1, prepend=array.dtype.type(0))  # wraps around
            planes = np.ascontiguousarray(change).view("u1").reshape(-1, array.itemsize)
            blocks.append(planes.T.tobytes())
        else:
            blocks.append(array.tobytes())
    text = json.dumps(header).encode()
    raw = len(text).to_bytes(4, "little") + text + b"".join(blocks)
    return gzip.compress(raw, compresslevel=9, mtime=0)


def unpack(data: bytes) -> dict[str, np.ndarray]:
    raw = gzip.decompress(data)
    start = 4 + int.from_bytes(raw[:4], "little")
    arrays = {}
    for entry in json.loads(raw[4:start]):
        dtype = np.dtype("<" + entry["type"])
        size = int(np.prod(entry["shape"])) * dtype.itemsize
        block = raw[start : start + size]
        start += size
        if dtype.kind == "u":
            planes = np.frombuffer(block, "u1").reshape(dtype.itemsize, -1)
            change = np.frombuffer(planes.T.tobytes(), dtype).reshape(entry["shape"])
            arrays[entry["name"]] = np.cumsum(change, axis=-1, dtype=dtype)
        else:
            arrays[entry["name"]] = np.frombuffer(block, dtype).reshape(entry["shape"])
    return arrays
