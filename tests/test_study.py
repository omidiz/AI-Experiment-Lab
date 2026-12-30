import json

import numpy as np
import pytest

from evolab.cli import main
from evolab.config import ExperimentConfig
from evolab.replay import unpack
from evolab.study import Prediction, Study, interval, load_study, summarise

STUDY = """
[study]
metric = "gift_rate"
[world]
size = 40.0
agents = 4
food = 4
steps = 30
giving = true
[evolution]
population = 8
lives = 4
generations = 2
[conditions.alone]
evolution.family = 1
[conditions.clones]
evolution.family = 4
world.gift_cost = 0.5
[[predictions]]
condition = "clones"
control = "alone"
direction = "more"
"""


def summary(difference, direction="more", noise=0.1):
    rng = np.random.default_rng(1)
    base = rng.normal(0, 5, 20)  # large variation shared by runs with the same seed
    rows = {
        "control": {s: {"m": base[s]} for s in range(20)},
        "test": {s: {"m": base[s] + difference + rng.normal(0, noise)} for s in range(20)},
    }
    configs = {name: ExperimentConfig() for name in rows}
    study = Study("m", configs, [Prediction("test", "control", direction)])
    return summarise(study, rows)["predictions"][0]


def test_a_clear_difference_is_found_despite_shared_variation():
    found = summary(0.5)
    assert found["supported"] and not found["opposite"]
    assert found["difference"] == pytest.approx(0.5, abs=0.1)
    assert summary(0.5, "less")["opposite"]


def test_the_interval_holds_the_truth_about_as_often_as_it_says():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        low, high = interval(rng.normal(3, 1, 20))
        hits += low <= 3 <= high
    assert 0.88 <= hits / 200 <= 0.99


def test_no_difference_is_not_mistaken_for_one():
    found = summary(0.0, noise=1.0)
    assert not found["supported"] and not found["opposite"]


def test_conditions_change_only_what_they_name(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(STUDY)
    study = load_study(path)
    alone, clones = study.conditions["alone"], study.conditions["clones"]
    assert (alone.evolution.family, clones.evolution.family) == (1, 4)
    assert (alone.world.gift_cost, clones.world.gift_cost) == (0.02, 0.5)
    assert alone.world.steps == clones.world.steps == 30
    path.write_text(STUDY.replace('control = "alone"', 'control = "nobody"'))
    with pytest.raises(ValueError, match="bad prediction"):
        load_study(path)


def test_study_from_the_command_line(tmp_path, capsys):
    path = tmp_path / "s.toml"
    path.write_text(STUDY)
    arguments = ["study", str(path), "--seeds", "0-1", "--out", str(tmp_path / "runs")]
    main([*arguments, "--save", str(tmp_path / "a.json")])
    assert "clones more than alone" in capsys.readouterr().out
    main([*arguments, "--save", str(tmp_path / "b.json")])
    assert "trained" not in capsys.readouterr().out  # finished runs are reused
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_export_replays_the_named_conditions(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(STUDY)
    runs, results, out = tmp_path / "runs", tmp_path / "s.json", tmp_path / "data"
    main(["study", str(path), "--seeds", "0-1", "--out", str(runs), "--save", str(results)])
    show = ["--show", "clones", "--results", str(results)]
    main(["export-study", str(runs), *show, "--out", str(out)])
    index = json.loads((out / "index.json").read_text())
    (replay,) = index["replays"]
    assert replay["condition"] == "clones" and len(set(replay["relatives"])) == 1
    assert index["results"]["s"] == json.loads(results.read_text())
    motion = unpack((out / replay["motion"]).read_bytes())
    assert motion["gifts"].shape[1] == replay["gifts"]
