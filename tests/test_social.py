import numpy as np
import pytest

from evolab.brains import genome_size
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.evolution import assign_groups, live
from evolab.policies import random_policy, rollout
from evolab.world import GIVE, World

SOCIAL = WorldConfig(size=40, agents=8, food=6, steps=300, heavy=6, giving=True, start_energy=1.0)


def place(world, position, food=((90, 90),)):
    world.position[0] = position
    world.food[0] = food


def act(world, give=()):
    action = np.zeros((*world.energy.shape, world.config.outputs))
    if world.config.giving:
        action[..., GIVE] = -1
        action[0, list(give), GIVE] = 1
    return action


def test_ledger_balances_with_every_rule_on():
    seeds = [0, 1, 2]
    world = rollout(SOCIAL, seeds, random_policy(SOCIAL, seeds))
    assert world.gifts.sum() > 0
    assert world.heavy_eaten.sum() > 0
    assert not world.alive.all()
    ledger = SOCIAL.start_energy + world.gained - world.spent
    np.testing.assert_allclose(world.energy, ledger, atol=1e-9)
    assert (world.energy >= 0).all()
    assert (world.gifts <= world.chances).all()


def test_a_social_world_does_not_depend_on_its_batch():
    together = rollout(SOCIAL, [4, 5], random_policy(SOCIAL, [4, 5]))
    alone = rollout(SOCIAL, [5], random_policy(SOCIAL, [5]))
    np.testing.assert_array_equal(alone.energy[0], together.energy[1])
    np.testing.assert_array_equal(alone.heavy[0], together.heavy[1])


@pytest.mark.parametrize("company", [1, 2, 3])
def test_heavy_food_takes_company_and_is_shared(company):
    config = WorldConfig(agents=3, food=1, heavy=1, heavy_energy=6.0, idle_cost=0, move_cost=0)
    world = World(config, [0])
    place(world, [[50, 50], [52, 50], [50, 52]][:company] + [[10, 10]] * (3 - company))
    world.heavy[0] = [[50, 50]]
    world.step(act(world))
    expected = [6.0 / company] * company if company > 1 else [0.0]
    np.testing.assert_allclose(world.gained[0], expected + [0.0] * (3 - len(expected)))
    assert world.heavy_eaten[0] == (company > 1)
    assert np.allclose(world.heavy[0], [[50, 50]]) == (company == 1)


def test_the_dead_do_not_help_with_heavy_food():
    world = World(WorldConfig(agents=2, food=1, heavy=1), [0])
    place(world, [[50, 50], [51, 50]])
    world.heavy[0] = [[50, 50]]
    world.alive[0, 1] = False
    world.step(act(world))
    assert world.heavy_eaten[0] == 0


def test_a_gift_goes_to_the_closest_living_agent_in_reach():
    config = WorldConfig(agents=4, food=1, giving=True, gift_cost=0.5, idle_cost=0, move_cost=0)
    world = World(config, [0])
    place(world, [[50, 50], [51, 50], [53, 50], [80, 80]])
    world.alive[0, 1] = False
    world.energy[0, 1] = 0
    world.step(act(world, give=[0, 1, 3]))  # 1 is dead, 3 is out of reach of everybody
    np.testing.assert_allclose(world.energy[0], [4.5, 0, 6.5, 5])
    assert world.receiver[0].tolist() == [2, -1, -1, -1]
    assert world.gifts[0].tolist() == [1, 0, 0, 0]
    assert world.chances[0].tolist() == [1, 0, 1, 0]


def test_nobody_gives_more_than_they_have():
    config = WorldConfig(agents=2, food=1, giving=True, gift_cost=0.5, idle_cost=0, move_cost=0)
    world = World(config, [0])
    place(world, [[50, 50], [51, 50]])
    world.energy[0, 0] = 0.2
    world.step(act(world, give=[0]))
    np.testing.assert_allclose(world.energy[0], [0, 5.6])
    assert not world.alive[0, 0]


def families(family, **world):
    return ExperimentConfig(
        WorldConfig(size=50, agents=8, food=10, **world),
        EvolutionConfig(population=64, lives=8, family=family),
    )


@pytest.mark.parametrize(("family", "relatedness"), [(1, 0), (2, 1 / 7), (4, 3 / 7), (8, 1)])
def test_families_change_company_but_not_the_number_of_lives(family, relatedness):
    config = families(family)
    groups = assign_groups(config, np.random.default_rng(0))
    assert groups.shape == (64, 8) == (config.worlds, 8)
    np.testing.assert_array_equal(np.bincount(groups.ravel()), 8)
    same = groups[:, :, None] == groups[:, None, :]
    others = (same.sum(axis=2) - 1) / 7
    np.testing.assert_allclose(others, relatedness)  # for every single agent
    assert config.relatedness == pytest.approx(relatedness)


@pytest.mark.parametrize("family", [1, 2, 4, 8])
def test_giving_pays_exactly_when_hamiltons_rule_says_so(family):
    """Half of the genomes always give and half never do, and otherwise all behave alike."""
    config = families(family, giving=True, gift_cost=0.02, steps=200, food_energy=0.0)
    config = ExperimentConfig(
        WorldConfig(**{**vars(config.world), "start_energy": 50.0}), config.evolution
    )
    population = np.zeros((64, genome_size(config.world, config.evolution.hidden)))
    giver = np.arange(64) % 2 == 0
    population[:, -1] = np.where(giver, 1.0, -1.0)
    gaps, chances = [], []
    for generation in range(8):
        fitness, world = live(config, population, 0, generation)
        gaps.append(fitness[giver].mean() - fitness[~giver].mean())
        chances.append(world.chances.mean())
    # Companions outside the family are any of the 63 other genomes, 31 of a giver's own kind.
    r = config.relatedness
    r -= (1 - r) / 63
    expected = np.mean(chances) * config.world.gift_cost * (r * config.world.gift_worth - 1)
    error = np.std(gaps, ddof=1) / np.sqrt(len(gaps))
    assert np.mean(gaps) == pytest.approx(expected, abs=4 * error)
    assert np.sign(np.mean(gaps)) == (1 if r > 1 / 3 else -1)
