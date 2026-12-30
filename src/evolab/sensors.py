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
OBS_SIZE = SPEED + 1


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
    angle = np.arctan2(delta[..., 1], delta[..., 0]) - heading[..., None]
    sector = np.floor(angle / SECTOR_WIDTH + 0.5).astype(np.int64) % SECTORS
    proximity = np.maximum(0.0, 1.0 - distance / vision)
    out = np.empty((*heading.shape, SECTORS))
    for k in range(SECTORS):
        out[..., k] = np.where(sector == k, proximity, 0.0).max(axis=-1)
    return out
