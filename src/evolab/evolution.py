"""A generational genetic algorithm: live, compare, copy with mutations, repeat.

Every random generator is derived from (purpose, seed, generation). Generation ``g`` therefore
unfolds the same way whether a run was interrupted before it or not.
"""

from __future__ import annotations

import numpy as np

from evolab.brains import genome_size, network_policy
from evolab.config import EvolutionConfig, ExperimentConfig
from evolab.policies import rollout
from evolab.world import World

INIT, GROUPING, WORLDS, REPRODUCTION = 1, 2, 3, 4


def stream(purpose: int, seed: int, generation: int) -> np.random.Generator:
    return np.random.default_rng([purpose, seed, generation])


def initial_population(config: ExperimentConfig, seed: int) -> np.ndarray:
    e = config.evolution
    size = (e.population, genome_size(config.world, e.hidden))
    return stream(INIT, seed, 0).normal(0.0, e.init_sigma, size)


def assign_groups(config: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    """Which genome lives where: genome numbers shaped ``(worlds, agents)``.

    Every genome appears ``lives`` times whatever the family size, which only decides how many of
    its copies share a world. Conditions with different families therefore test equally many genomes
    equally often.
    """
    e = config.evolution
    families = config.world.agents // e.family  # per world
    rounds = [
        rng.permutation(e.population).reshape(-1, families).repeat(e.family, axis=1)
        for _ in range(e.lives // e.family)
    ]
    return np.concatenate(rounds)


def net_energy(world: World) -> np.ndarray:
    """The quantity under selection."""
    return world.gained - world.spent


def live(
    config: ExperimentConfig, population: np.ndarray, seed: int, generation: int
) -> tuple[np.ndarray, World]:
    """Live all lives of one generation in fresh worlds. Returns fitness per genome, the worlds."""
    groups = assign_groups(config, stream(GROUPING, seed, generation))
    world_seeds = [[WORLDS, seed, generation, w] for w in range(config.worlds)]
    policy = network_policy(population[groups], config.world, config.evolution.hidden)
    world = rollout(config.world, world_seeds, policy)
    fitness = np.zeros(len(population))
    np.add.at(fitness, groups, net_energy(world))
    return fitness / config.evolution.lives, world


def reproduce(
    population: np.ndarray,
    fitness: np.ndarray,
    config: EvolutionConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Next generation: the elites unchanged, then mutated children of tournament winners."""
    elites = population[np.argsort(-fitness, kind="stable")[: config.elites]]
    children = len(population) - len(elites)
    contenders = rng.integers(0, len(population), (children, config.tournament))
    winners = contenders[np.arange(children), fitness[contenders].argmax(axis=1)]
    noise = rng.normal(0.0, config.mutation_sigma, (children, population.shape[1]))
    return np.concatenate([elites, population[winners] + noise])
