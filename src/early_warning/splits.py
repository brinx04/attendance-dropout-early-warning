"""Train on earlier course runs, test on a later one, and respect the calendar."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

HORIZON = 28  # predict leaving within this many days

# OULAD gives only the month each run starts (B = February, J = October).
STARTS = {
    "2013B": date(2013, 2, 1),
    "2013J": date(2013, 10, 1),
    "2014B": date(2014, 2, 1),
    "2014J": date(2014, 10, 1),
}


@dataclass(frozen=True)
class Split:
    name: str
    train: tuple[str, ...]
    test: str


DEV = (
    Split("dev-2013J", ("2013B",), "2013J"),
    Split("dev-2014B", ("2013B", "2013J"), "2014B"),
)
FINAL = Split("final-2014J", ("2013B", "2013J", "2014B"), "2014J")


def training_rows(rows: pl.DataFrame, split: Split) -> pl.DataFrame:
    """Rows whose 28-day outcome was already known when the test run started.

    2013J was still running when 2014B began, so its later weeks are left out there.
    """
    start = STARTS[split.test]
    days_before = {r: (start - STARTS[r]).days for r in split.train}
    if min(days_before.values()) <= 0:
        raise ValueError("training runs must start before the test run")
    return rows.filter(pl.col("run").is_in(split.train)).filter(
        pl.col("day") + HORIZON <= pl.col("run").replace_strict(days_before, return_dtype=pl.Int32)
    )


def held_out_rows(rows: pl.DataFrame, split: Split) -> pl.DataFrame:
    return rows.filter(pl.col("run") == split.test)
