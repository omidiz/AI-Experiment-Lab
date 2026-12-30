import numpy as np
import pytest

from evolab.brains import genome_size
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.evolution import live
from evolab.metrics import alignment, inequality, neighbour_distance
from evolab.policies import random_policy, rollout
from evolab.world import ATTACK, THRUST, World

FREE = {"idle_cost": 0, "move_cost": 0}  # living costs nothing, to count only attacks


def world_with(positions, **config):
    world = World(WorldConfig(agents=len(positions), food=1, attacking=True, **config), [0])
    world.position[0] = positions
    world.heading[0] = 0
    world.food[0] = [[90, 90]]
    return world


def act(world, attackers=(), thrust=0.0):
    action = np.zeros((*world.energy.shape, world.config.outputs))
    action[..., THRUST] = thrust
    action[..., ATTACK] = -1
    action[0, list(attackers), ATTACK] = 1
    return action


def test_ledger_balances_with_every_rule_on():
    config = WorldConfig(
        size=40, agents=8, food=3, steps=300, heavy=3, giving=True, attacking=True, start_energy=1
    )
    world = rollout(config, [0, 1, 2], random_policy(config, [0, 1, 2]))
    assert min(world.attacks.sum(), world.gifts.sum(), world.heavy_eaten.sum()) > 0
    assert not world.alive.all()
    ledger = config.start_energy + world.gained - world.spent
    np.testing.assert_allclose(world.energy, ledger, atol=1e-9)
    assert (world.energy >= 0).all()
    assert (world.attacks <= world.attack_chances).all()


def test_an_attacker_takes_from_the_closest_living_agent_and_stands_still():
    world = world_with([[50, 50], [51, 50], [53, 50], [80, 80]], attack_take=0.5, **FREE)
    world.alive[0, 1] = False
    world.energy[0, 1] = 0
    world.step(act(world, attackers=[0, 1, 3], thrust=1))  # 1 is dead, 3 has nobody in reach
    np.testing.assert_allclose(world.energy[0], [5.5, 0, 4.5, 5])
    np.testing.assert_allclose(world.position[0, :, 0], [50, 51, 54, 81])
    assert world.victim[0].tolist() == [2, -1, -1, -1]
    assert world.attacks[0].tolist() == [1, 0, 0, 0]
    assert world.attack_chances[0].tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize(("energy", "share"), [(5.0, 0.5), (0.6, 0.3)])
def test_attackers_share_what_the_victim_has(energy, share):
    world = world_with([[50, 50], [48, 50], [53, 50]], attack_take=0.5, attack_radius=4, **FREE)
    world.energy[0, 0] = energy
    world.step(act(world, attackers=[1, 2]))
    np.testing.assert_allclose(world.energy[0], [max(0, energy - 1), 5 + share, 5 + share])
    assert world.alive[0].tolist() == [energy > 1, True, True]


def test_two_agents_attacking_each_other_gain_nothing():
    world = world_with([[50, 50], [51, 50]], **FREE)
    world.step(act(world, attackers=[0, 1], thrust=1))
    np.testing.assert_allclose(world.energy[0], 5)
    np.testing.assert_allclose(world.position[0, :, 0], [50, 51])


def test_inert_attacks_take_nothing_and_stop_nobody():
    world = world_with([[50, 50], [51, 50]], attack_take=0, **FREE)
    world.step(act(world, attackers=[0], thrust=1))
    np.testing.assert_allclose(world.energy[0], 5)
    np.testing.assert_allclose(world.position[0, :, 0], [51, 52])
    assert world.attacks[0].tolist() == [1, 0]


@pytest.mark.parametrize("family", [1, 8])
def test_attacking_pays_among_strangers_but_not_among_clones(family):
    """Half of the genomes always attack and half never do. There is no food worth having."""
    config = ExperimentConfig(
        WorldConfig(
            size=50, agents=8, food=1, food_energy=0, steps=200, attacking=True, start_energy=50
        ),
        EvolutionConfig(population=64, lives=8, family=family),
    )
    population = np.zeros((64, genome_size(config.world, config.evolution.hidden)))
    attacker = np.arange(64) % 2 == 0
    population[:, -1] = np.where(attacker, 1.0, -1.0)
    gaps = []
    for generation in range(8):
        fitness, world = live(config, population, 0, generation)
        gaps.append(fitness[attacker].mean() - fitness[~attacker].mean())
    # What attackers save by standing still would otherwise hide that clones gain nothing.
    saved = config.world.move_cost * 0.25 * world.attacks.sum() / 256
    if family == 1:
        assert np.mean(gaps) > 4 * np.std(gaps, ddof=1) / np.sqrt(8) + saved
    else:
        assert np.mean(gaps) == pytest.approx(saved, rel=0.2)


def test_whoever_cannot_see_others_senses_only_the_rest():
    seeing, blind = (World(WorldConfig(see_others=see), [0]) for see in (True, False))
    a, b = seeing.observe(), blind.observe()
    assert a[..., 8:16].any() and not b[..., 8:16].any()
    a[..., 8:16] = 0
    np.testing.assert_array_equal(a, b)


def test_neighbour_distance_across_the_edge_and_without_the_dead():
    world = world_with([[1, 50], [98, 50], [98, 54], [50, 50]])
    world.alive[0, 3] = False
    np.testing.assert_allclose(neighbour_distance(world), [(3 + 3 + 4) / 3])
    world.alive[0] = [True, False, False, False]
    assert np.isnan(neighbour_distance(world)[0])


def test_alignment():
    world = world_with([[10, 10], [20, 20], [30, 30], [40, 40]])
    np.testing.assert_allclose(alignment(world), 1)
    world.heading[0] = [0, np.pi, np.pi / 2, -np.pi / 2]
    np.testing.assert_allclose(alignment(world), 0, atol=1e-12)
    world.alive[0] = [True, False, True, False]
    np.testing.assert_allclose(alignment(world), np.sqrt(0.5))


def test_inequality():
    amounts = np.array([[2.0, 2, 2, 2], [0, 0, 0, 1], [0, 0, 0, 0], [1, 3, 1, 3]])
    np.testing.assert_allclose(inequality(amounts), [0, 0.75, 0, 0.25])
