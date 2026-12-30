import numpy as np

from evolab.cli import main
from evolab.config import WorldConfig
from evolab.policies import BASELINES, rollout


def test_seeing_food_beats_moving_blindly():
    config = WorldConfig(steps=400)
    seeds = range(8)
    eaten = {
        name: rollout(config, seeds, make(config, seeds)).eaten.mean(axis=1)
        for name, make in BASELINES.items()
    }
    # In every single world, not only on average.
    assert np.all(eaten["greedy"] > 2 * eaten["straight"])
    assert np.all(eaten["greedy"] > 2 * eaten["random"])


def test_cli_runs_end_to_end(capsys):
    main(["baselines", "experiments/smoke.toml", "--worlds", "2"])
    out = capsys.readouterr().out
    assert all(name in out for name in BASELINES)
    main(["bench", "--steps", "5"])
    assert "steps/s" in capsys.readouterr().out
