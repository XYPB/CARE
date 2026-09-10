from __future__ import annotations

import argparse
import json

from .baselines import run_paper_baselines
from .config import ConfigError, load_config
from .data import prepare_data
from .evaluate_cli import evaluate_from_config
from .runtime import run_inference
from .training import render_command, run_training


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a dotted config value")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print actions without executing model workloads")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="care", description="CARE medical reasoning pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="Prepare and validate datasets")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    _common(data_commands.add_parser("prepare", help="Run a configured preparation operation"))
    _common(commands.add_parser("train", help="Run a canonical training stage"))
    _common(commands.add_parser("infer", help="Run CARE-Flow or CARE-Coord"))
    _common(commands.add_parser("evaluate", help="Evaluate CARE or baseline predictions"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config, args.set)
        if args.command == "data":
            result = prepare_data(config, args.dry_run)
        elif args.command == "train":
            command = run_training(config, args.dry_run)
            result = {"stage": config["stage"], "command": render_command(command), "dry_run": args.dry_run}
        elif args.command == "infer":
            result = run_inference(config, args.dry_run)
        else:
            result = run_paper_baselines(config, args.dry_run) if "baselines" in config else evaluate_from_config(config, args.dry_run)
        print(json.dumps(result, indent=2))
        return 0
    except (ConfigError, ValueError, RuntimeError) as error:
        raise SystemExit(f"care: {error}") from error

