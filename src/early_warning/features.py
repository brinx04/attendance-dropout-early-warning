"""Features for one decision day, built only from what staff could know that morning.

Day T means the start of day T: events dated T or later have not happened yet.
`known_before` removes them first, and every feature is computed from what is left.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl

from early_warning.data import Tables

# OULAD gives the day work was handed in, not the day the mark came back. A mark is
# hidden for two weeks after submission. See docs/decisions/0002-time-rules.md.
MARK_DELAY = 14
FIRST_ACTIVITY_DAY = -25  # earliest day in the activity log
WEEKS = range(2, 29)  # decision weeks; day T = 7 * week

COURSE = ["module", "run"]
GROUPS = ["gender", "age_band", "disability", "imd_band"]  # for the audit, never inputs

BASIC = [
    "days_silent",
    "never_active",
    "active_days_7",
    "active_days_28",
    "active_share",
    "clicks_7",
    "clicks_28",
    "missed_share",
    "missed_latest",
    "late_share",
    "mean_score",
    "has_score",
    "registered_early",
    "previous_attempts",
    "credits",
]
# Counts for the explanations. Not inputs: how many pieces are due says which course and
# year this is, not how the student is doing, and that does not carry over to a new run.
COUNTS = ["due", "missed"]
CLASS = [  # what is usual on this course this week, for explanations
    "class_days_silent",
    "class_active_share",
    "class_active_days_28",
    "class_missed_latest",
    "class_mean_score",
]
RELATIVE = ["days_silent_rank", "active_days_7_rank", "clicks_28_rank", "missed_gap", "score_gap"]


def known_before(t: Tables, day: int, activity_delay: int = 0) -> Tables:
    """Return the tables as they stood at the start of `day`.

    `activity_delay` simulates an activity feed that arrives that many days late.
    """
    return replace(
        t,
        enrolments=t.enrolments.filter(
            pl.col("registered").is_null() | (pl.col("registered") < day)
        ),
        exits=t.exits.filter(pl.col("left") < day),
        activity=t.activity.filter(pl.col("day") < day - activity_delay),
        submissions=t.submissions.filter(pl.col("submitted") < day).with_columns(
            score=pl.when(pl.col("banked") | (pl.col("submitted") + MARK_DELAY < day)).then("score")
        ),
        # The assessment timetable is published before the course starts, so it stays whole.
    )


def with_class_context(rows: pl.DataFrame) -> pl.DataFrame:
    """Add what is usual on each student's course this week."""
    return rows.with_columns(
        class_days_silent=pl.col("days_silent").median().over(COURSE),
        class_active_share=(pl.col("active_days_7") > 0).mean().over(COURSE),
        class_active_days_28=pl.col("active_days_28").median().over(COURSE),
        class_missed_latest=pl.col("missed_latest").mean().over(COURSE),
        class_mean_score=pl.col("mean_score").mean().over(COURSE),
    )


def features_as_of(t: Tables, day: int, activity_delay: int = 0) -> pl.DataFrame:
    """One row per student still enrolled at the start of `day`."""
    k = known_before(t, day, activity_delay)
    base = k.enrolments.join(k.exits, on="eid", how="anti")
    last = pl.col("day").max()
    clicks = pl.col("clicks")

    def within(days: int) -> pl.Expr:
        return pl.col("day") >= day - days

    activity = k.activity.group_by("eid").agg(
        days_silent=day - 1 - last,
        active_days_7=within(7).sum(),
        active_days_28=within(28).sum(),
        active_since_start=(pl.col("day") >= 0).sum(),
        clicks_7=clicks.filter(within(7)).sum().log1p(),
        clicks_28=clicks.filter(within(28)).sum().log1p(),
    )
    due = k.assessments.filter(pl.col("due") < day)
    work = (
        base.select("eid", *COURSE)
        .join(due, on=COURSE)
        .join(k.submissions, on=["eid", "id_assessment"], how="left")
        .sort("eid", "due", "id_assessment")
        .group_by("eid")
        .agg(
            due=pl.len(),
            missed=pl.col("submitted").is_null().sum(),
            missed_latest=pl.col("submitted").is_null().last().cast(pl.Int8),
            # Work not handed in counts as missed, not late.
            late_share=(pl.col("submitted") > pl.col("due")).fill_null(False).mean(),
        )
    )
    scores = k.submissions.group_by("eid").agg(mean_score=pl.col("score").mean())
    zero_if_none = [
        "active_days_7", "active_days_28", "active_since_start", "clicks_7", "clicks_28",
        "due", "missed", "missed_latest", "late_share",
    ]  # fmt: skip
    out = (
        base.join(activity, on="eid", how="left")
        .join(work, on="eid", how="left")
        .join(scores, on="eid", how="left")
        .with_columns(
            day=pl.lit(day, pl.Int32),
            week=pl.lit(day // 7, pl.Int32),
            never_active=pl.col("days_silent").is_null().cast(pl.Int8),
            days_silent=pl.col("days_silent").fill_null(day - FIRST_ACTIVITY_DAY),
            has_score=pl.col("mean_score").is_not_null().cast(pl.Int8),
            registered_early=-pl.col("registered").fill_null(0),
        )
        .with_columns(pl.col(zero_if_none).fill_null(0))
        .with_columns(
            active_share=pl.col("active_since_start") / day,
            missed_share=pl.col("missed") / pl.max_horizontal("due", 1),
        )
    )

    def rank(column: str) -> pl.Expr:
        return (pl.col(column).rank("average").over(COURSE) - 0.5) / pl.len().over(COURSE)

    # Compare each student with classmates on the same course in the same week.
    out = out.with_columns(
        days_silent_rank=rank("days_silent"),
        active_days_7_rank=rank("active_days_7"),
        clicks_28_rank=rank("clicks_28"),
        missed_gap=pl.col("missed_share") - pl.col("missed_share").mean().over(COURSE),
        score_gap=(pl.col("mean_score") - pl.col("mean_score").mean().over(COURSE)).fill_null(0),
    )
    out = with_class_context(out)
    keep = ["eid", "student", *COURSE, "day", "week", *BASIC, *RELATIVE, *COUNTS]
    return out.select(*keep, *CLASS, *GROUPS).sort("eid")


def panel(t: Tables, weeks=WEEKS, activity_delay: int = 0) -> pl.DataFrame:
    """Stack the weekly snapshots. No outcome columns are added here."""
    return pl.concat([features_as_of(t, 7 * w, activity_delay) for w in weeks])


def add_outcomes(snapshots: pl.DataFrame, t: Tables, horizon: int = 28) -> pl.DataFrame:
    """Attach what happened next. Used for training labels and scoring only.

    `last_active` is the final day with any activity before leaving.
    """
    last = (
        t.activity.join(t.exits, on="eid", how="left")
        .filter(pl.col("left").is_null() | (pl.col("day") < pl.col("left")))
        .group_by("eid")
        .agg(last_active=pl.col("day").max())
    )
    return (
        snapshots.join(t.exits, on="eid", how="left")
        .join(last, on="eid", how="left")
        .with_columns(
            leaves_soon=(pl.col("left") < pl.col("day") + horizon).fill_null(False),
            leaves_ever=pl.col("left").is_not_null(),
        )
    )
