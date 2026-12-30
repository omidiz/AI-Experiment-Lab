import json

import numpy as np
import pytest

from evolab import runner
from evolab.cli import main
from evolab.config import EvolutionConfig, ExperimentConfig, WorldConfig


def tiny(generations: int, **evolution) -> ExperimentConfig:
    return ExperimentConfig(
        WorldConfig(agents=4, food=5, steps=30),
        EvolutionConfig(population=8, generations=generations, hidden=3, elites=1, **evolution),
    )


def test_an_interrupted_run_ends_like_an_uninterrupted_one(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "SAVE_EVERY", 2)
    monkeypatch.setattr(runner, "ALSO_SAVE", ())
    runner.train(tiny(7), 0, tmp_path / "whole")

    class Interrupted(Exception):
        pass

    def stop(row):
        if row["generation"] == 5:  # after the save at 4, so that generation 4 is repeated
            raise Interrupted

    with pytest.raises(Interrupted):
        runner.train(tiny(7), 0, tmp_path / "parts", stop)
    assert runner.saved_generations(tmp_path / "parts") == [0, 2, 4]
    runner.train(tiny(7), 0, tmp_path / "parts")

    whole, parts = (runner.load_population(tmp_path / d, 7) for d in ("whole", "parts"))
    np.testing.assert_array_equal(whole, parts)
    assert (tmp_path / "whole/history.csv").read_text() == (
        tmp_path / "parts/history.csv"
    ).read_text()
    assert [r["generation"] for r in runner.read_history(tmp_path / "parts")] == list(range(7))


def test_a_run_can_be_extended_but_not_changed(tmp_path):
    runner.train(tiny(2), 0, tmp_path)
    runner.train(tiny(3), 0, tmp_path)
    assert runner.saved_generations(tmp_path) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="other settings"):
        runner.train(tiny(3, mutation_sigma=0.5), 0, tmp_path)
    with pytest.raises(ValueError, match="other settings"):
        runner.train(tiny(3), 1, tmp_path)


def test_config_survives_the_round_trip(tmp_path):
    runner.train(tiny(1), 0, tmp_path)
    assert runner.read_config(tmp_path) == tiny(1)


def test_train_and_evaluate_from_the_command_line(tmp_path, capsys):
    out = tmp_path / "smoke"
    main(["train", "experiments/smoke.toml", "--seeds", "0-1", "--jobs", "2", "--out", str(out)])
    main(["evaluate", str(out), "--save", str(tmp_path / "result.json")])
    assert "blind to food" in capsys.readouterr().out
    result = json.loads((tmp_path / "result.json").read_text())
    assert [row["run"] for row in result["runs"]] == ["seed-0", "seed-1"]
    assert set(result["baselines"]) == {"random", "straight", "greedy"}
