"""Command line. `early-warning all` goes from raw data to every table and chart."""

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
    seq = commands.add_parser("sequence", help="compare the sequence model (needs PyTorch)")
    seq.add_argument("which", choices=["dev", "final"])
    commands.add_parser("report", help="rebuild docs/RESULTS.md and the charts")
    commands.add_parser("export", help="save the model and the demo data")
    commands.add_parser("all", help="download, evaluate every run, and write the report")
    args = parser.parse_args()

    if args.command != "report":
        from early_warning.data import download

        download()
    if args.command in ("evaluate", "all"):
        which = getattr(args, "which", "all")
        splits = {"dev": DEV, "final": (FINAL,), "all": (*DEV, FINAL)}[which]
        # Share the cores, so parallel runs do not fight over them.
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 4)))
        with ProcessPoolExecutor(max_workers=2) as pool:
            for line in pool.map(_evaluate, splits):
                print(line, flush=True)
    if args.command == "sequence":
        from early_warning.compare_sequence import write_comparison

        for split in {"dev": DEV, "final": (FINAL,)}[args.which]:
            print(write_comparison(split), flush=True)
    if args.command in ("export", "all"):
        from early_warning.export import export

        print(*export(), sep="\n")
    if args.command in ("report", "all"):
        from early_warning.report import write_report

        write_report()
        print("docs/RESULTS.md")


if __name__ == "__main__":
    main()
