"""Decide whom to contact this week, and replay a whole term to see who was reached."""

from __future__ import annotations

import numpy as np
import polars as pl

COOLDOWN_WEEKS = 4
SILENT_AFTER = 7  # days without activity
MIN_NOTICE = 7  # a contact this close to leaving is too late to count


CONTACT, WAIT, REENGAGE = "contact", "wait", "re-engage"


def is_reachable(rows: pl.DataFrame, feed_delay: int = 0) -> np.ndarray:
    """Was the student active in the last 7 days the activity feed covers?"""
    return rows["days_silent"].to_numpy() - feed_delay < SILENT_AFTER


def status(rows: pl.DataFrame, feed_delay: int = 0) -> np.ndarray:
    """Sort every enrolled student into one of three groups.

    `wait` is for students who are quiet, but no more than their class allows for. Over a
    holiday the median classmate is quiet too, so silence there is not yet a warning.
    """
    silent, class_silent = (
        rows[c].to_numpy() - feed_delay for c in ("days_silent", "class_days_silent")
    )
    return np.where(
        silent < SILENT_AFTER,
        CONTACT,
        np.where(silent < SILENT_AFTER + class_silent, WAIT, REENGAGE),
    )


def plan_week(
    score: np.ndarray, reachable: np.ndarray, resting: np.ndarray, capacity: int
) -> np.ndarray:
    """Rows to contact this week, highest score first.

    `resting` marks students contacted in the last few weeks. They are not repeated.
    """
    if capacity < 0:
        raise ValueError("capacity cannot be negative")
    order = np.argsort(-score, kind="stable")
    return order[(reachable & ~resting)[order]][:capacity]


def replay(
    rows: pl.DataFrame,
    score: np.ndarray,
    share: float,
    reachable: np.ndarray | None = None,
) -> pl.DataFrame:
    """Run the planner week by week and return every contact with what happened next.

    Capacity is `share` of the students enrolled that week, across all courses. With no
    `reachable` mask, every enrolled student can be contacted.
    """
    can_reach = np.ones(rows.height, bool) if reachable is None else reachable
    week, eid = rows["week"].to_numpy(), rows["eid"].to_numpy()
    last_contact = np.full(eid.max() + 1, -COOLDOWN_WEEKS)
    chosen = []
    for w in np.unique(week):
        here = np.flatnonzero(week == w)
        resting = w - last_contact[eid[here]] < COOLDOWN_WEEKS
        contact = plan_week(score[here], can_reach[here], resting, int(share * len(here)))
        chosen.append(here[contact])
        last_contact[eid[here[contact]]] = w
    notice = pl.col("left") - pl.col("day")
    in_time = (notice >= MIN_NOTICE).fill_null(False)
    return rows[np.concatenate(chosen)].select(
        "eid",
        "student",
        "week",
        "day",
        "leaves_soon",
        "leaves_ever",
        notice=notice,
        # Reached while active: some activity in the 7 days before the contact.
        reached_active=in_time & (pl.col("active_days_7") > 0),
        # Stricter: the student came back at least once after the contact, before leaving.
        reached_before_silence=in_time & (pl.col("last_active") >= pl.col("day")).fill_null(False),
    )


def leavers(rows: pl.DataFrame) -> pl.DataFrame:
    """Everyone who left after the first decision day: the people a planner could reach."""
    return rows.filter("leaves_ever").unique("eid").sort("eid").select("eid", "student", "left")


def summarise(
    contacts: list[pl.DataFrame], rows: pl.DataFrame, draws: int = 500, seed: int = 7
) -> dict[str, np.ndarray]:
    """Planner metrics, averaged over repeats (random policies) with student resampling.

    The contact decisions stay fixed; the resampling shows how much the results depend on
    which students happened to be enrolled.
    """
    ids = np.unique(rows["student"].to_numpy())
    counts = np.random.default_rng(seed).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=draws
    )
    counts = np.vstack([np.ones(len(ids), dtype=int), counts]).astype(np.float64)

    def per_student(students: pl.Series, values: np.ndarray) -> np.ndarray:
        at = np.searchsorted(ids, students.to_numpy())
        return counts @ np.bincount(at, weights=values, minlength=len(ids))

    gone = leavers(rows)
    n_leavers = per_student(gone["student"], np.ones(gone.height))
    out: dict[str, list] = {}

    def add(name: str, value: np.ndarray) -> None:
        out.setdefault(name, []).append(value)

    for c in contacts:
        for kind in ("reached_active", "reached_before_silence"):
            hit = c.filter(pl.col(kind)).unique("eid")
            add(kind, per_student(hit["student"], np.ones(hit.height)) / n_leavers)
        total = per_student(c["student"], np.ones(c.height))
        for name, column in (("left_within_28_days", "leaves_soon"), ("left_ever", "leaves_ever")):
            add(name, per_student(c["student"], c[column].to_numpy().astype(float)) / total)
        first = c.filter("reached_active").group_by("eid").agg(pl.col("notice").max())
        add("median_days_notice", np.full(draws + 1, first["notice"].median() or np.nan))
        add("contacts", np.full(draws + 1, float(c.height)))
    return {k: np.mean(v, axis=0) for k, v in out.items()}
