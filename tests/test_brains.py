import numpy as np
import pytest

from evolab import sensors
from evolab.brains import genome_size, network_policy
from evolab.config import WorldConfig
from evolab.world import THRUST, TURN

WORLD = WorldConfig()


def test_batched_network_matches_one_agent_at_a_time():
    rng = np.random.default_rng(0)
    hidden = 5
    genomes = rng.normal(size=(3, 4, genome_size(WORLD, hidden)))
    obs = rng.normal(size=(3, 4, WORLD.inputs))
    batched = network_policy(genomes, WORLD, hidden)(obs)
    n = WORLD.inputs
    for b in range(3):
        for a in range(4):
            g = genomes[b, a]
            inner = [
                np.tanh(sum(obs[b, a, i] * g[i * hidden + h] for i in range(n)) + g[n * hidden + h])
                for h in range(hidden)
            ]
            rest = g[(n + 1) * hidden :]
            out = [
                np.tanh(
                    sum(inner[h] * rest[h * 2 + k] for h in range(hidden)) + rest[2 * hidden + k]
                )
                for k in range(2)
            ]
            expected = [(out[THRUST] + 1) / 2, out[TURN]]
            np.testing.assert_allclose(batched[b, a], expected)


def test_blinding_changes_only_the_chosen_senses():
    rng = np.random.default_rng(1)
    genomes = rng.normal(size=(1, 2, genome_size(WORLD, 4)))
    obs = rng.uniform(size=(1, 2, WORLD.inputs))
    before = obs.copy()
    blind = network_policy(genomes, WORLD, 4, blind_to=sensors.FOOD)(obs)
    np.testing.assert_array_equal(obs, before)
    without_food = obs.copy()
    without_food[..., sensors.FOOD] = 0
    np.testing.assert_array_equal(blind, network_policy(genomes, WORLD, 4)(without_food))
    assert not np.allclose(blind, network_policy(genomes, WORLD, 4)(obs))


def test_wrong_genome_length_is_rejected():
    with pytest.raises(ValueError, match="expected"):
        network_policy(np.zeros((1, 1, 10)), WORLD, 4)
