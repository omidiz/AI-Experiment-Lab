"""What an agent perceives.

The view around an agent is split into 8 equal sectors that turn with it. Sector 0 is centred
straight ahead and the numbering follows increasing angle. For each kind of object, each sector
reports the proximity of the closest one: 0 = nothing in range, 1 = touching.
"""

from __future__ import annotations

import numpy as np

SECTORS = 8
SECTOR_WIDTH = 2 * np.pi / SECTORS

FOOD = slice(0, SECTORS)
OTHERS = slice(SECTORS, 2 * SECTORS)
ENERGY = 2 * SECTORS
SPEED = ENERGY + 1
HEAVY = slice(SPEED + 1, SPEED + 1 + SECTORS)  # only in worlds with heavy food


def displacement(origin: np.ndarray, target: np.ndarray, size: float) -> np.ndarray:
    """Shortest vectors ``(B, N, M, 2)`` from ``(B, N, 2)`` to ``(B, M, 2)`` across the edges."""
    delta = target[:, None, :, :] - origin[:, :, None, :]
    return delta - size * np.round(delta / size)


def sector_proximity(
    delta: np.ndarray, distance: np.ndarray, heading: np.ndarray, vision: float
) -> np.ndarray:
    """Proximity of the closest target per sector, ``(B, N, SECTORS)``.

    Give targets that must be ignored an infinite ``distance``.
    """
    out = np.zeros((*heading.shape, SECTORS))
    # Most targets are out of range, so only the visible ones are worth the trigonometry.
    world, agent, target = visible = np.nonzero(distance < vision)
    seen = delta[world, agent, target]
    angle = np.arctan2(seen[:, 1], seen[:, 0]) - heading[world, agent]
    sector = np.floor(angle / SECTOR_WIDTH + 0.5).astype(np.int64) % SECTORS
    np.maximum.at(out, (world, agent, sector), 1.0 - distance[visible] / vision)
    return out
