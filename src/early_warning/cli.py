"""Command line: `early-warning evaluate dev` or `early-warning evaluate final`."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

from early_warning.splits import DEV, FINAL, Split


def _evaluate(split: Split) -> str:
    from early_warning.evaluate import evaluate

    start = time.perf_counter()
    evaluate(split)
    return f"{split.name}: results/{split.name}.json ({time.perf_counter() - start:.0f} s)"


def main() -> None:
    parser = argparse.ArgumentParser(prog="early-warning")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch and check the data")
    ev = commands.add_parser("evaluate", help="score one or more held-out course runs")
    ev.add_argument("which", choices=["dev", "final", "all"])
    args = parser.parse_args()

    from early_warning.data import download

    download()
    if args.command == "evaluate":
        splits = {"dev": DEV, "final": (FINAL,), "all": (*DEV, FINAL)}[args.which]
        # Share the cores, so parallel runs do not fight over them.
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 4)))
        with ProcessPoolExecutor(max_workers=2) as pool:
            for line in pool.map(_evaluate, splits):
                print(line, flush=True)


if __name__ == "__main__":
    main()
