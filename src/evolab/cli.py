"""Command line entry point."""

from __future__ import annotations

import argparse
import json

import numpy as np

from evolab.bench import bench
from evolab.config import load_config
from evolab.policies import BASELINES, rollout


def _baselines(args: argparse.Namespace) -> None:
    config = load_config(args.config)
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


def _bench(args: argparse.Namespace) -> None:
    result = bench(steps=args.steps, agents=args.agents, worlds=args.worlds)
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

    p = commands.add_parser("bench", help="measure simulation speed")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--agents", type=int, default=32)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--json", action="store_true", help="also print the final state")
    p.set_defaults(run=_bench)

    args = parser.parse_args(argv)
    args.run(args)
