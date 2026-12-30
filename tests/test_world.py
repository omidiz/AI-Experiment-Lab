import numpy as np
import pytest

from evolab import sensors
from evolab.config import WorldConfig
from evolab.policies import BASELINES, random_policy, rollout
from evolab.world import THRUST, TURN, World

SMALL = WorldConfig(agents=12, food=30, steps=200)


def place(world: World, position, heading=None, food=None) -> None:
    """Put world 0 in a known state."""
    world.position[0] = position
    if heading is not None:
        world.heading[0] = heading
    if food is not None:
        world.food[0] = food


def idle(world: World) -> np.ndarray:
    return np.zeros((*world.energy.shape, 2))


def test_same_seed_gives_same_history():
    a, b = (rollout(SMALL, [3], random_policy(SMALL, [3])) for _ in range(2))
    np.testing.assert_array_equal(a.position, b.position)
    np.testing.assert_array_equal(a.food, b.food)
    np.testing.assert_array_equal(a.energy, b.energy)


def test_different_seeds_differ():
    world = World(SMALL, [0, 1])
    assert not np.allclose(world.position[0], world.position[1])


@pytest.mark.parametrize("name", BASELINES)
def test_a_world_does_not_depend_on_its_batch(name):
    seeds = [5, 6, 7]
    together = rollout(SMALL, seeds, BASELINES[name](SMALL, seeds))
    for i, seed in enumerate(seeds):
        alone = rollout(SMALL, [seed], BASELINES[name](SMALL, [seed]))
        np.testing.assert_array_equal(alone.position[0], together.position[i])
        np.testing.assert_array_equal(alone.energy[0], together.energy[i])


@pytest.mark.parametrize("name", BASELINES)
def test_energy_ledger_balances(name):
    config = WorldConfig(agents=12, food=5, steps=600, start_energy=2.0)
    world = rollout(config, [0, 1], BASELINES[name](config, [0, 1]))
    ledger = config.start_energy + world.gained - world.spent
    np.testing.assert_allclose(world.energy, ledger, atol=1e-9)  # rounding builds up near zero
    np.testing.assert_allclose(world.gained, world.eaten * config.food_energy)
    assert (world.energy >= 0).all()
    np.testing.assert_array_equal(world.alive, world.energy > 0)


def test_dead_agents_stay_put_and_do_not_eat():
    config = WorldConfig(agents=1, food=1, start_energy=0.01, idle_cost=0.02)
    world = World(config, [0])
    place(world, [[50, 50]], [0.0], [[10, 10]])
    world.step(idle(world))
    assert not world.alive[0, 0]
    place(world, [[50, 50]], food=[[50, 50]])
    action = idle(world)
    action[..., THRUST] = 1
    world.step(action)
    np.testing.assert_array_equal(world.position[0, 0], [50, 50])
    assert world.eaten[0, 0] == 0
    assert world.energy[0, 0] == 0
    assert not world.observe().any()


def test_movement_wraps_around_the_edge_and_respects_limits():
    config = WorldConfig(agents=1, food=1)
    world = World(config, [0])
    place(world, [[99.5, 50]], [0.0], [[10, 10]])
    action = idle(world)
    action[..., THRUST] = 99.0  # clipped to full speed
    world.step(action)
    np.testing.assert_allclose(world.position[0, 0], [0.5, 50])
    action[..., TURN] = -99.0
    world.step(action)
    np.testing.assert_allclose(world.heading[0, 0], -config.max_turn)


def test_closest_agent_wins_contested_food():
    config = WorldConfig(agents=2, food=1)
    world = World(config, [0])
    place(world, [[51.0, 50], [49.5, 50]], [0.0, 0.0], [[50, 50]])
    world.step(idle(world))
    assert world.eaten[0].tolist() == [0, 1]
    assert not np.allclose(world.food[0, 0], [50, 50])  # regrew somewhere else


def test_an_agent_eats_one_item_per_step():
    config = WorldConfig(agents=1, food=3)
    world = World(config, [0])
    place(world, [[50, 50]], [0.0], [[50, 50], [50.5, 50], [51, 50]])
    world.step(idle(world))
    assert world.eaten[0, 0] == 1


@pytest.mark.parametrize("heading", [0.0, 1.0, np.pi, -2.5])
@pytest.mark.parametrize("sector", range(sensors.SECTORS))
def test_food_is_seen_in_the_right_sector_across_edges(heading, sector):
    config = WorldConfig(agents=1, food=1)
    world = World(config, [0])
    angle = heading + sector * sensors.SECTOR_WIDTH
    corner = np.array([0.5, 99.5])
    food = (corner + 5 * np.array([np.cos(angle), np.sin(angle)])) % config.size
    place(world, [corner], [heading], [food])
    seen = world.observe()[0, 0, sensors.FOOD]
    expected = np.zeros(sensors.SECTORS)
    expected[sector] = 1 - 5 / config.vision
    np.testing.assert_allclose(seen, expected, atol=1e-9)


def test_agents_see_each_other_but_not_themselves_or_the_dead():
    config = WorldConfig(agents=3, food=1)
    world = World(config, [0])
    place(world, [[50, 50], [60, 50], [50, 55]], [0.0, 0.0, 0.0], [[5, 5]])
    world.alive[0, 2] = False
    seen = world.observe()[0, 0, sensors.OTHERS]
    np.testing.assert_allclose(seen, [0.5, 0, 0, 0, 0, 0, 0, 0])


def test_wrong_action_shape_is_rejected():
    world = World(SMALL, [0])
    with pytest.raises(ValueError, match="expected"):
        world.step(np.zeros((12, 2)))
