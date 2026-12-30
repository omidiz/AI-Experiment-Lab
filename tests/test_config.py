import ast
import sys
from pathlib import Path

import pytest

import evolab
from evolab.config import ExperimentConfig, WorldConfig, load_config
from evolab.study import load_study


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_values_override_defaults(tmp_path):
    config = load_config(write(tmp_path, "[world]\nagents = 8\n"))
    assert config == ExperimentConfig(WorldConfig(agents=8))


@pytest.mark.parametrize(
    "text",
    [
        "[world]\nagnets = 7\n",
        "[wrld]\nagents = 7\n",
        "[world]\nagents = 0\n",
        "[world]\nvision = 60.0\n",
        "[world]\nmove_cost = -1.0\n",
        "[world]\nagents = 7\n",  # does not divide the population
        "[evolution]\nelites = 128\n",
    ],
)
def test_mistakes_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize("path", sorted(Path("experiments").glob("*.toml")), ids=str)
def test_shipped_experiments_load(path):
    if "[study]" in path.read_text(encoding="utf-8"):
        assert load_study(path).predictions
    else:
        load_config(path)


def test_engine_imports_only_numpy_and_the_standard_library():
    """Anything else would stop the engine from running in the browser."""
    allowed = set(sys.stdlib_module_names) | {"numpy", "evolab"}
    for source in Path(evolab.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module]
            assert {n.split(".")[0] for n in names} <= allowed, source
