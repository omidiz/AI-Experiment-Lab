"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from evolab import runner, study
from evolab.bench import bench
from evolab.config import ExperimentConfig, load_config
from evolab.policies import BASELINES, rollout


def _baselines(args: argparse.Namespace) -> None:
    config = load_config(args.config).world
    seeds = range(args.seed, args.seed + args.worlds)
    print(f"{args.worlds} worlds, {config.agents} agents, {config.steps} steps")
    print(f"{'policy':<10}{'food eaten':>12}{'± sd':>8}{'net energy':>12}{'survival':>10}")
    for name, make in BASELINES.items():
        world = rollout(config, seeds, make(config, seeds))
        per_world = world.eaten.mean(axis=1)  # worlds, not agents, are the independent samples
        spread = per_world.std(ddof=1) if args.worlds > 1 else float("nan")
        net = np.mean(world.gained - world.spent)
        alive = np.mean(world.alive)
        print(f"{name:<10}{per_world.mean():>12.2f}{spread:>8.2f}{net:>12.2f}{alive:>10.0%}")


def _parallel(jobs: int, function: Callable, tasks: Iterable[tuple]) -> list:
    """``[function(*task) for task in tasks]`` spread over processes."""
    tasks = list(tasks)
    if jobs == 1:
        return [function(*task) for task in tasks]
    # Imported here because browsers cannot start processes.
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    for library in ("OMP", "OPENBLAS", "MKL"):  # one thread per process, or they fight for cores
        os.environ.setdefault(f"{library}_NUM_THREADS", "1")
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        return [f.result() for f in [pool.submit(function, *task) for task in tasks]]


def _train_one(config: ExperimentConfig, seed: int, run: Path) -> None:
    def report(row: dict) -> None:
        if row["generation"] % runner.SAVE_EVERY == 0:
            print(
                f"seed {seed}  generation {row['generation']:>4}  "
                f"food {row['eaten_mean']:6.2f}  survival {row['survival']:4.0%}",
                flush=True,
            )

    runner.train(config, seed, run, report)


def _train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    out = args.out or Path("runs") / Path(args.config).stem
    _parallel(args.jobs, _train_one, [(config, s, out / f"seed-{s}") for s in args.seeds])
    print(f"saved in {out}")


def _evaluate(args: argparse.Namespace) -> None:
    runs = sorted(args.directory.glob("seed-*"), key=lambda p: int(p.name.split("-")[1]))
    if not runs:
        raise SystemExit(f"no runs in {args.directory}")
    config = runner.read_config(runs[0])
    tasks = [(runner.evaluate_run, run) for run in runs]
    tasks += [(runner.evaluate_baseline, config, name) for name in BASELINES]
    results = _parallel(args.jobs, _call, tasks)
    rows, baselines = results[: len(runs)], dict(zip(BASELINES, results[len(runs) :], strict=True))

    print(f"food eaten per agent, mean over {len(runner.TEST_SEEDS)} unseen worlds")
    print(
        f"{'run':<10}{'first gen':>11}{'last gen':>11}{'blind to food':>15}{'blind to others':>17}"
    )
    for row in rows:
        print(
            f"{row['run']:<10}{row['first_generation']:>11.2f}{row['last_generation']:>11.2f}"
            f"{row['last_generation_blind_to_food']:>15.2f}"
            f"{row['last_generation_blind_to_others']:>17.2f}"
        )
    print("  ".join(f"{name} {value:.2f}" for name, value in baselines.items()))
    if args.save:
        text = json.dumps({"baselines": baselines, "runs": rows}, indent=2)
        args.save.write_text(text + "\n", encoding="utf-8")


def _train_quietly(config: ExperimentConfig, seed: int, run: Path) -> None:
    before = runner.saved_generations(run)
    runner.train(config, seed, run, save_every=50)  # a study has many runs, so save less
    if before[-1:] != [config.evolution.generations]:
        print(f"trained {run}", flush=True)


def _study(args: argparse.Namespace) -> None:
    """Train every condition with every seed, then test the predictions."""
    plan = study.load_study(args.study)
    out = args.out or Path("runs") / args.study.stem
    cells = [(name, seed) for seed in args.seeds for name in plan.conditions]
    runs = [out / name / f"seed-{seed}" for name, seed in cells]
    tasks = [
        (plan.conditions[name], seed, run) for (name, seed), run in zip(cells, runs, strict=True)
    ]
    _parallel(args.jobs, _train_quietly, tasks)
    rows: dict[str, dict[int, dict]] = {name: {} for name in plan.conditions}
    measured = _parallel(args.jobs, study.measure, [(run,) for run in runs])
    for (name, seed), row in zip(cells, measured, strict=True):
        rows[name][seed] = row
    result = study.summarise(plan, rows)

    print(f"{plan.metric}, mean of {len(args.seeds)} runs with 95% interval")
    for name, c in result["conditions"].items():
        low, high = c["interval_95"]
        print(f"  {name:<18}{c['means'][plan.metric]:>8.3f}  [{low:.3f}, {high:.3f}]")
    for p in result["predictions"]:
        low, high = p["interval_corrected"]
        verdict = "supported" if p["supported"] else "OPPOSITE" if p["opposite"] else "not shown"
        print(
            f"  {p['condition']} {p['direction']} than {p['control']}: {verdict}, "
            f"{p['difference']:+.3f} [{low:+.3f}, {high:+.3f}]"
        )
    if args.save:
        args.save.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def _export(args: argparse.Namespace) -> None:
    index = runner.export(args.directory, args.results, args.generations, args.out)
    for replay in index["replays"]:
        size = sum((args.out / replay[part]).stat().st_size for part in ("motion", "mind"))
        print(
            f"generation {replay['generation']:>4}  food {replay['eaten']:>5}  "
            f"alive {replay['alive']:>3}  {size / 1e3:>5.0f} kB"
        )


def _export_study(args: argparse.Namespace) -> None:
    results = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in args.results}
    for replay in study.export_study(args.directory, args.show, results, args.out)["replays"]:
        size = sum((args.out / replay[part]).stat().st_size for part in ("motion", "mind"))
        print(
            f"{replay['condition']:<18} food {replay['eaten']:>4}  "
            f"heavy {replay['heavy_eaten']:>3}  gifts {replay['gifts']:>5}  "
            f"attacks {replay['attacks']:>5}  {size / 1e3:>4.0f} kB"
        )


def _call(function: Callable, *args: object) -> object:
    return function(*args)


def _seeds(text: str) -> list[int]:
    """``"3"`` or an inclusive range such as ``"0-4"``."""
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def _bench(args: argparse.Namespace) -> None:
    result = bench(args.steps, args.agents, args.worlds, args.policy)
    if args.json:
        print(json.dumps(result))
        return
    rate = result["steps_per_second"]
    print(f"{rate:,.0f} steps/s ({rate * args.worlds * args.agents:,.0f} agent-steps/s)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="evolab", description=__doc__)
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("baselines", help="compare the hand-written behaviours")
    p.add_argument("config")
    p.add_argument("--seed", type=int, default=0, help="seed of the first world")
    p.add_argument("--worlds", type=int, default=20)
    p.set_defaults(run=_baselines)

    p = commands.add_parser("train", help="evolve neural networks; continues interrupted runs")
    p.add_argument("config")
    p.add_argument("--seeds", type=_seeds, default=[0], help='one seed or a range like "0-4"')
    p.add_argument("--jobs", type=int, default=1, help="runs to train at the same time")
    p.add_argument("--out", type=Path, help="default: runs/<name of the config file>")
    p.set_defaults(run=_train)

    p = commands.add_parser("evaluate", help="test trained populations in unseen worlds")
    p.add_argument("directory", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path, help="also write the numbers to this JSON file")
    p.set_defaults(run=_evaluate)

    p = commands.add_parser("study", help="train and compare the conditions of a study")
    p.add_argument("study", type=Path)
    p.add_argument("--seeds", type=_seeds, default=list(range(20)))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, help="default: runs/<name of the study file>")
    p.add_argument("--save", type=Path, help="also write the results to this JSON file")
    p.set_defaults(run=_study)

    p = commands.add_parser("export", help="write the data of the browser viewer")
    p.add_argument("directory", type=Path)
    p.add_argument("--results", type=Path, required=True, help="JSON file from evaluate --save")
    p.add_argument(
        "--generations",
        type=lambda text: [int(g) for g in text.split(",")],
        default=[0, 1, 2, 5, 10, 50, 200],
    )
    p.add_argument("--out", type=Path, default=Path("web/public/data"))
    p.set_defaults(run=_export)

    p = commands.add_parser("export-study", help="write the data of the page about a study")
    p.add_argument("directory", type=Path, help="runs of the study to replay")
    p.add_argument(
        "--show", type=lambda t: t.split(","), required=True, help="conditions to replay"
    )
    p.add_argument("--results", type=Path, nargs="+", required=True, help="files from study --save")
    p.add_argument("--out", type=Path, required=True, help="a folder in web/public/data")
    p.set_defaults(run=_export_study)

    p = commands.add_parser("bench", help="measure simulation speed")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--agents", type=int, default=32)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--policy", choices=["greedy", "network", "social"], default="network")
    p.add_argument("--json", action="store_true", help="also print the final state")
    p.set_defaults(run=_bench)

    args = parser.parse_args(argv)
    args.run(args)
