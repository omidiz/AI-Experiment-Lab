import numpy as np

from evolab.brains import genome_size
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.evolution import assign_groups, initial_population, live, reproduce


def test_every_genome_lives_exactly_once():
    config = ExperimentConfig()
    groups = assign_groups(config, np.random.default_rng(0))
    assert groups.shape == (4, 32)
    assert sorted(groups.ravel()) == list(range(128))


def test_fitness_goes_back_to_the_genome_that_earned_it():
    # With worthless food, net energy is minus the cost of moving, which each genome fixes exactly
    # through the bias of its thrust output.
    world = WorldConfig(agents=4, food=1, steps=20, food_energy=0.0)
    config = ExperimentConfig(world, EvolutionConfig(population=12, hidden=2, elites=0))
    population = np.zeros((12, genome_size(2)))
    bias = np.linspace(-2, 2, 12)
    population[:, -2] = bias
    speed = (np.tanh(bias) + 1) / 2
    expected = -world.steps * (world.idle_cost + world.move_cost * speed**2)
    for generation in range(3):  # a different shuffle each time
        fitness, _ = live(config, population, seed=0, generation=generation)
        np.testing.assert_allclose(fitness, expected)


def test_generations_use_different_worlds_and_groups():
    config = ExperimentConfig(WorldConfig(agents=4, steps=5), EvolutionConfig(population=8))
    population = initial_population(config.evolution, 0)
    _, a = live(config, population, 0, 0)
    _, b = live(config, population, 0, 1)
    _, again = live(config, population, 0, 0)
    assert not np.allclose(a.food, b.food)
    np.testing.assert_array_equal(a.position, again.position)


def test_elites_survive_unchanged_and_children_are_mutated():
    config = EvolutionConfig(population=20, elites=3)
    rng = np.random.default_rng(0)
    population = rng.normal(size=(20, 6))
    fitness = rng.permutation(20).astype(float)
    following = reproduce(population, fitness, config, rng)
    best = np.argsort(-fitness)[:3]
    np.testing.assert_array_equal(following[:3], population[best])
    for child in following[3:]:
        assert not (child == population).all(axis=1).any()


def test_evolution_solves_a_problem_with_a_known_answer():
    config = EvolutionConfig(population=60)
    rng = np.random.default_rng(0)
    target = rng.normal(size=10)

    def error(population):
        return np.linalg.norm(population - target, axis=1)

    population = rng.normal(size=(60, 10))
    start = error(population).mean()
    for _ in range(80):
        population = reproduce(population, -error(population), config, rng)
    assert error(population).mean() < start / 5

    drifting = rng.normal(size=(60, 10))  # control: without selection there is no progress
    for _ in range(80):
        drifting = reproduce(drifting, np.zeros(60), config, rng)
    assert error(drifting).mean() > start / 2
