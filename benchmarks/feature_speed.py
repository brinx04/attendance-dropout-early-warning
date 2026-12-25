"""Time the first version's per-student loops against column operations.

Both sides build the same four features from the same OULAD weekly table and must agree.

    uv run python benchmarks/feature_speed.py [--runs 3]
"""

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path

import numpy as np
import polars as pl

from early_warning.data import load
from early_warning.evaluate import provenance
from early_warning.features import WEEKS, panel

V1 = Path(__file__).parents[1] / "legacy/v1/feature_engineering.py"
LAST_WEEK = 33


def weekly_table(t) -> pl.DataFrame:
    """OULAD in the column layout the first version expects: one row per student-week."""
    grid = t.enrolments.select(student_id="eid").join(
        pl.DataFrame({"week": range(1, LAST_WEEK + 1)}), how="cross"
    )
    week = lambda c: (pl.col(c) // 7 + 1).cast(pl.Int64)  # noqa: E731
    active = t.activity.group_by(student_id="eid", week=week("day")).agg(attended_classes=pl.len())
    work = t.submissions.group_by(student_id="eid", week=week("submitted")).agg(
        assignment_submitted=pl.lit(1), test_score=pl.col("score").mean()
    )
    return (
        grid.join(active, on=["student_id", "week"], how="left")
        .join(work, on=["student_id", "week"], how="left")
        .with_columns(total_classes=pl.lit(7))
        .fill_null(0)
        .sort("student_id", "week")
    )


def fast(df: pl.DataFrame, threshold: float = 0.65) -> pl.DataFrame:
    x, y = pl.col("week"), pl.col("test_score")
    low = pl.col("attended_classes") / pl.col("total_classes") < threshold
    # Each good week starts a new block, so counting low weeks per block gives the streaks.
    streaks = (
        df.with_columns(low=low, block=(~low).cum_sum().over("student_id"))
        .group_by("student_id", "block")
        .agg(pl.col("low").sum())
        .group_by("student_id")
        .agg(max_consecutive_absences=pl.col("low").max())
    )
    return (
        df.group_by("student_id")
        .agg(
            attendance_rate=pl.col("attended_classes").sum() / pl.col("total_classes").sum(),
            submission_rate=pl.col("assignment_submitted").mean(),
            test_score_trend=pl.cov(x, y) / x.var(),
        )
        .join(streaks, on="student_id")
        .sort("student_id")
    )


def timed(fn, runs: int):
    out, seconds = None, []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        seconds.append(time.perf_counter() - start)
    return out, {"median_s": round(statistics.median(seconds), 3), "runs": runs,
                 "all_s": [round(s, 3) for s in seconds]}  # fmt: skip


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--runs", type=int, default=3)
    runs = args.parse_args().runs
    spec = importlib.util.spec_from_file_location("v1", V1)
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)

    tables = load()
    weekly = weekly_table(tables)
    pandas_weekly = weekly.to_pandas()
    slow_out, slow = timed(lambda: v1.build_feature_table(pandas_weekly), runs)
    fast_out, quick = timed(lambda: fast(weekly), max(runs, 5))
    slow_out = slow_out.sort_values("student_id")
    for c in fast_out.columns:
        np.testing.assert_allclose(fast_out[c].to_numpy(), slow_out[c].to_numpy(), atol=1e-8)
    _, weeks = timed(lambda: panel(tables), max(runs, 5))
    about = provenance()
    result = {
        "date": about["date"],
        "commit": about["commit"],
        "machine": about["machine"],
        "rows": weekly.height,
        "enrolments": tables.enrolments.height,
        "before_v1_loops": slow,
        "after_column_operations": quick,
        "speedup": round(slow["median_s"] / quick["median_s"], 1),
        "outputs_match": True,
        f"full_pipeline_features_{len(WEEKS)}_weeks": weeks,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/feature_speed.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
