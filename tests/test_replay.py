import json

import numpy as np

from evolab import runner
from evolab.brains import genome_size, network_policy
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig
from evolab.policies import rollout
from evolab.replay import FULL, input_layout, pack, record, unpack
from evolab.world import World

CONFIG = WorldConfig(agents=6, food=30, steps=300, start_energy=1.5)
GENOMES = np.random.default_rng(3).normal(0, 0.8, (6, genome_size(CONFIG, 4)))


def around(a, b, full):
    """Distance on a circle of length ``full``."""
    return np.abs((a - b + full / 2) % full - full / 2)


def test_packing_is_lossless_and_repeatable():
    rng = np.random.default_rng(0)
    arrays = {
        "a": rng.integers(0, FULL, (3, 2, 50)).astype("<u2"),
        "b": rng.integers(0, 256, (4, 7)).astype("u1"),
        "c": rng.normal(size=(2, 5)).astype("<f4"),
        "none": np.zeros((2, 0), "<u2"),
    }
    back = unpack(pack(arrays))
    assert list(back) == list(arrays)
    for name, array in arrays.items():
        np.testing.assert_array_equal(back[name], array)
        assert back[name].shape == array.shape
    assert pack(arrays) == pack(arrays)


def test_a_recording_retells_the_life_it_recorded():
    recording = record(CONFIG, 9, GENOMES, 4)
    motion = unpack(pack(recording.motion))
    mind = unpack(pack(recording.mind))
    policy = network_policy(GENOMES[None], CONFIG, 4)
    from_mind = network_policy(mind["genomes"][None].astype(float), CONFIG, 4)

    world = World(CONFIG, [9])
    food = motion["first_food"].astype(float)
    eaten = np.zeros(6, int)
    for frame in range(CONFIG.steps + 1):
        size = CONFIG.size
        position = motion["position"][:, :, frame] / FULL * size
        assert around(position, world.position[0], size).max() <= size / FULL
        heading = motion["heading"][:, frame] / FULL * 2 * np.pi
        assert around(heading, world.heading[0], 2 * np.pi).max() < 1e-4
        energy = motion["energy"][:, frame] / 100
        assert np.abs(energy - world.energy[0]).max() <= 0.01 + 1e-9
        np.testing.assert_array_equal(energy > 0, world.alive[0])

        steps, items = motion["regrown"][:2]
        now = steps == frame
        food[items[now]] = motion["regrown"][2:, now].T
        assert around(food / FULL * size, world.food[0], size).max() <= size / FULL
        np.add.at(eaten, motion["meals"][1, motion["meals"][0] == frame], 1)
        np.testing.assert_array_equal(eaten, world.eaten[0])

        obs = world.observe()
        action = policy(obs)
        seen = mind["senses"][None, :, :, frame] / 255
        np.testing.assert_allclose(from_mind(seen)[world.alive], action[world.alive], atol=0.03)
        if frame < CONFIG.steps:
            world.step(action)
    assert eaten.sum() > 0
    assert not world.alive.all()  # so that the dead were covered too
    np.testing.assert_array_equal(world.position, recording.world.position)


def test_export_shows_the_first_test_world(tmp_path):
    config = ExperimentConfig(
        WorldConfig(agents=4, food=9, steps=40),
        EvolutionConfig(population=8, generations=2, hidden=3, elites=1),
    )
    runner.train(config, 0, tmp_path / "runs/seed-0")
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps(
            {"baselines": {"greedy": 1.0}, "runs": [{"first_generation": 1, "last_generation": 2}]}
        )
    )
    runner.export(tmp_path / "runs", results, [0, 2], tmp_path / "data")
    index = json.loads((tmp_path / "data/index.json").read_text())
    assert [r["generation"] for r in index["replays"]] == [0, 2]
    assert len(index["history"]["seed-0"]) == 2

    population = runner.load_population(tmp_path / "runs/seed-0", 2)
    policy = network_policy(population[runner.test_groups(config)], config.world, 3)
    world = rollout(config.world, runner.TEST_SEEDS, policy)
    motion = unpack((tmp_path / "data" / index["replays"][1]["motion"]).read_bytes())
    assert motion["meals"].shape[1] == index["replays"][1]["eaten"] == world.eaten[0].sum()


def test_social_rules_are_recorded():
    config = WorldConfig(
        size=40, agents=6, food=5, steps=200, heavy=6, heavy_radius=8.0, giving=True
    )
    genomes = np.random.default_rng(1).normal(0, 0.8, (6, genome_size(config, 4)))
    recording = record(config, 2, genomes, 4)
    motion = unpack(pack(recording.motion))
    steps, givers, receivers = motion["gifts"].astype(int)
    assert len(steps) == recording.world.gifts.sum() > 0
    np.testing.assert_array_equal(np.bincount(givers, minlength=6), recording.world.gifts[0])
    assert (givers != receivers).all()
    assert motion["heavy_regrown"].shape[1] == recording.world.heavy_eaten[0] > 0
    heavy = motion["first_heavy"].copy()
    for _, item, x, y in motion["heavy_regrown"].T:
        heavy[item] = x, y
    gap = around(heavy / FULL * 40, recording.world.heavy[0], 40)
    assert gap.max() <= 40 / FULL


def test_attacks_are_recorded():
    config = WorldConfig(size=40, agents=6, food=5, steps=200, giving=True, attacking=True)
    genomes = np.random.default_rng(1).normal(0, 0.8, (6, genome_size(config, 4)))
    recording = record(config, 2, genomes, 4)
    steps, attackers, victims = unpack(pack(recording.motion))["attacks"].astype(int)
    assert len(steps) == recording.world.attacks.sum() > 0
    np.testing.assert_array_equal(np.bincount(attackers, minlength=6), recording.world.attacks[0])
    assert (attackers != victims).all()
    assert (steps >= 1).all() and (steps <= 200).all()
    layout = input_layout(config)
    assert (layout["give"], layout["attack"], layout["outputs"]) == (2, 3, 4)
