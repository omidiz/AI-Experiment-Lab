"""Measures of how the agents of a world relate to each other."""

from __future__ import annotations

import numpy as np

from evolab.world import World


def neighbour_distance(world: World) -> np.ndarray:
    """Mean distance from a living agent to the closest other one, per world. NaN if alone."""
    _, distance = world.to_others()
    closest = distance.min(axis=2)
    counts = world.alive & np.isfinite(closest)
    total = np.where(counts, closest, 0.0).sum(axis=1)
    number = counts.sum(axis=1)
    return np.where(number > 0, total / np.maximum(number, 1), np.nan)


def alignment(world: World) -> np.ndarray:
    """Length of the mean heading of the living, per world: 1 if all face the same way.

    It is above 0 by chance too, about 0.31 with 8 agents, so compare it with a control.
    """
    number = np.maximum(world.alive.sum(axis=1), 1)
    x = (np.cos(world.heading) * world.alive).sum(axis=1) / number
    y = (np.sin(world.heading) * world.alive).sum(axis=1) / number
    return np.hypot(x, y)


def inequality(amounts: np.ndarray) -> np.ndarray:
    """Gini coefficient of non-negative ``(B, N)`` amounts: 0 = all equal, near 1 = one has all."""
    ordered = np.sort(amounts, axis=1)
    n = amounts.shape[1]
    weights = 2 * np.arange(1, n + 1) - n - 1
    total = ordered.sum(axis=1)
    return (ordered * weights).sum(axis=1) / (n * np.where(total > 0, total, 1.0))


class Watch:
    """Averages of the measures above over all steps. Pass ``see`` to ``rollout``."""

    def __init__(self) -> None:
        self.distances: list[np.ndarray] = []
        self.alignments: list[np.ndarray] = []

    def see(self, world: World) -> None:
        self.distances.append(neighbour_distance(world))
        self.alignments.append(alignment(world))

    def means(self) -> dict[str, float]:
        return {
            "neighbour_distance": float(np.nanmean(self.distances)),
            "alignment": float(np.mean(self.alignments)),
        }
