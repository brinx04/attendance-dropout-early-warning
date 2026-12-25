"""Features for day T must not move when anything from day T onwards changes."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from early_warning.features import MARK_DELAY, features_as_of, known_before

DAYS = [14, 56, 98]


def with_events_on(t, day):
    """Put an exit and a due submission exactly on `day`, the easiest boundary to get wrong."""
    scored = features_as_of(t, day - 1)["eid"]
    stays = scored.filter(~scored.is_in(t.exits["eid"].implode()))
    leaver, worker = stays[0], stays[1]
    due = t.assessments.filter(pl.col("due") < day)["id_assessment"]
    work = t.submissions.filter(
        (pl.col("eid") == worker) & pl.col("id_assessment").is_in(due.implode())
    )
    course = t.enrolments.filter(pl.col("eid") == worker).select("module", "run")
    first_due = t.assessments.join(course, on=["module", "run"]).sort("due")["id_assessment"][0]
    others = t.submissions.join(
        work.select("eid", "id_assessment"), on=["eid", "id_assessment"], how="anti"
    ).filter((pl.col("eid") != worker) | (pl.col("id_assessment") != first_due))
    new = pl.DataFrame(
        [(worker, first_due, day, False, 70)], schema=t.submissions.schema, orient="row"
    )
    return replace(
        t,
        exits=pl.concat([t.exits, pl.DataFrame([(leaver, day)], t.exits.schema, orient="row")]),
        submissions=pl.concat([others, new]),
    )


def delete_future(t, day):
    return replace(
        t,
        enrolments=t.enrolments.filter(pl.col("registered") < day),
        exits=t.exits.filter(pl.col("left") < day),
        activity=t.activity.filter(pl.col("day") < day),
        submissions=t.submissions.filter(pl.col("submitted") < day),
    )


def scramble_future(t, day):
    rng = np.random.default_rng(1)
    late = pl.col("submitted") + MARK_DELAY >= day
    return replace(
        t,
        exits=t.exits.with_columns(
            left=pl.when(pl.col("left") >= day).then(pl.col("left") + 50).otherwise("left")
        ),
        activity=t.activity.with_columns(
            clicks=pl.when(pl.col("day") >= day).then(99_999).otherwise("clicks")
        ),
        submissions=t.submissions.with_columns(
            # A mark that has not been returned yet can be anything.
            score=pl.when(late & ~pl.col("banked"))
            .then(pl.Series(rng.integers(0, 100, t.submissions.height)))
            .otherwise("score"),
            submitted=pl.when(pl.col("submitted") >= day)
            .then(pl.col("submitted") + 30)
            .otherwise("submitted"),
        ),
    )


@pytest.mark.parametrize("day", DAYS)
@pytest.mark.parametrize("change", [delete_future, scramble_future])
def test_features_ignore_the_future(tables, day, change):
    if day >= 21:  # the first assessment is due on day 20
        tables = with_events_on(tables, day)
    changed = change(tables, day)
    assert any(
        not getattr(changed, n).equals(getattr(tables, n))
        for n in ("exits", "activity", "submissions")
    )
    assert_frame_equal(features_as_of(tables, day), features_as_of(changed, day))


@pytest.mark.parametrize("day", DAYS)
def test_the_check_above_can_fail(tables, day):
    """Changing the day before T does move the features."""
    past = replace(tables, activity=tables.activity.filter(pl.col("day") < day - 1))
    assert not features_as_of(tables, day).equals(features_as_of(past, day))


def test_students_who_have_left_are_not_scored(tables):
    day = 56
    left = tables.exits.filter(pl.col("left") < day)["eid"]
    leaving_today_or_later = tables.exits.filter(pl.col("left") >= day)["eid"]
    scored = features_as_of(tables, day)["eid"]
    assert left.len() > 0 and not scored.is_in(left.implode()).any()
    assert leaving_today_or_later.is_in(scored.implode()).all()


def test_marks_wait_for_the_return_delay(tables):
    row = tables.submissions.filter(~pl.col("banked")).row(0, named=True)

    def score_on(day):
        return (
            known_before(tables, day)
            .submissions.filter(
                (pl.col("eid") == row["eid"]) & (pl.col("id_assessment") == row["id_assessment"])
            )["score"]
            .item()
        )

    assert score_on(row["submitted"] + 1) is None
    assert score_on(row["submitted"] + MARK_DELAY) is None
    assert score_on(row["submitted"] + MARK_DELAY + 1) == row["score"]


def test_late_registration_and_missing_registration(tables):
    first, second = tables.enrolments["eid"][:2]
    t = replace(
        tables,
        enrolments=tables.enrolments.with_columns(
            registered=pl.when(pl.col("eid") == first)
            .then(20)
            .when(pl.col("eid") == second)
            .then(None)
            .otherwise("registered")
        ),
        exits=tables.exits.filter(~pl.col("eid").is_in([first, second])),
    )
    early = features_as_of(t, 14)["eid"]
    assert first not in early and second in early
    assert first in features_as_of(t, 21)["eid"]


def test_a_delayed_feed_hides_recent_activity(tables):
    now, late = features_as_of(tables, 56), features_as_of(tables, 56, activity_delay=7)
    assert now["active_days_7"].sum() > 0 and late["active_days_7"].sum() == 0
