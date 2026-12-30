"""Small neural networks, one per agent, stored as flat vectors ("genomes")."""

from __future__ import annotations

import numpy as np

from evolab import sensors
from evolab.policies import Policy
from evolab.world import ACTION_SIZE, THRUST


def genome_size(hidden: int) -> int:
    return (sensors.OBS_SIZE + 1) * hidden + (hidden + 1) * ACTION_SIZE


def unpack(genomes: np.ndarray, hidden: int) -> tuple[np.ndarray, ...]:
    """Split ``(..., genome_size)`` into input weights, input bias, output weights, output bias."""
    lead = genomes.shape[:-1]
    sizes = [sensors.OBS_SIZE * hidden, hidden, hidden * ACTION_SIZE, ACTION_SIZE]
    if genomes.shape[-1] != sum(sizes):
        raise ValueError(f"genome has {genomes.shape[-1]} values, expected {sum(sizes)}")
    w1, b1, w2, b2 = np.split(genomes, np.cumsum(sizes)[:-1], axis=-1)
    return (
        w1.reshape(*lead, sensors.OBS_SIZE, hidden),
        b1,
        w2.reshape(*lead, hidden, ACTION_SIZE),
        b2,
    )


def network_policy(genomes: np.ndarray, hidden: int, blind_to: slice | None = None) -> Policy:
    """Behaviour of agents driven by ``genomes`` ``(B, N, genome_size)``.

    ``blind_to`` silences some inputs, to test whether the networks rely on them.
    """
    w1, b1, w2, b2 = unpack(genomes, hidden)

    def act(obs: np.ndarray) -> np.ndarray:
        if blind_to is not None:
            obs = obs.copy()
            obs[..., blind_to] = 0.0
        inner = np.tanh((obs[..., None, :] @ w1)[..., 0, :] + b1)
        action = np.tanh((inner[..., None, :] @ w2)[..., 0, :] + b2)
        action[..., THRUST] = (action[..., THRUST] + 1) / 2  # speed runs from 0 to 1
        return action

    return act
