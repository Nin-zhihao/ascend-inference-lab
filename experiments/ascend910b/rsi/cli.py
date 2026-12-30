"""Minimal CLI for safe local planning and fixture-backed adjudication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import COMMANDS, DryRunRunner


def main() -> None:
    parser = argparse.ArgumentParser(prog="ascend910b-rsi")
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="print an allowlisted command plan without execution")
    plan.add_argument("command", choices=tuple(COMMANDS))
    plan.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    plan.add_argument("args", nargs="*")
    args = parser.parse_args()
    result = DryRunRunner(args.root).plan(args.command, args.args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
