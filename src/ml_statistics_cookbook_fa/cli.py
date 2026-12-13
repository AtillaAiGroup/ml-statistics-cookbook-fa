"""Command-line interface: ``atillai-cookbook``.

FA: فهرست دستورها، اجرای یک دستور، یا اجرای همه با خروجی واقعی بذردار.
EN: List recipes, run one, or run all — every demo is seeded, so the
printed numbers are exactly reproducible.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Optional, Sequence

from .registry import RECIPES, get_recipe, run_demo

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-cookbook",
        description=(
            "ML & Statistics Cookbook — 28 tested, stdlib-only recipes "
            "(Persian-first). AtillAI — https://atillai.ir"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list all recipes (slug, FA/EN title, category)")
    run = sub.add_parser("run", help="run one recipe demo by slug")
    run.add_argument("slug", help="recipe slug, see `atillai-cookbook list`")
    run.add_argument("--seed", type=int, default=42)
    run_all = sub.add_parser("run-all", help="run every recipe demo")
    run_all.add_argument("--seed", type=int, default=42)
    return parser


def _json_safe(value: object) -> object:
    """Replace non-finite floats with strings for strict JSON output."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _print_demo(slug: str, seed: int) -> None:
    recipe = get_recipe(slug)
    print(f"## {recipe.slug} — {recipe.title_fa} / {recipe.title_en}")
    print(json.dumps(_json_safe(run_demo(slug, seed=seed)),
                     indent=2, ensure_ascii=False, allow_nan=False))
    print()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            for r in RECIPES:
                print(f"{r.slug:32s} {r.title_fa} — {r.title_en}  [{r.category}]")
            print(f"\n{len(RECIPES)} recipes / دستور")
            return 0
        if args.command == "run":
            _print_demo(args.slug, args.seed)
            return 0
        if args.command == "run-all":
            for r in RECIPES:
                _print_demo(r.slug, args.seed)
            print(f"ran {len(RECIPES)} recipe demos (seed={args.seed})")
            return 0
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    return 2  # unreachable: argparse enforces a subcommand


if __name__ == "__main__":
    raise SystemExit(main())
