import numpy as np
import polars as pl
import pytest

from early_warning.planner import (
    RULES,
    is_reachable,
    leavers,
    plan_week,
    replay,
    status,
    summarise,
)


def weeks_of(eid, left=None, last_active=200, weeks=range(2, 12), **overrides):
    row = {
        "eid": eid, "student": eid, "days_silent": 1, "class_days_silent": 1.0,
        "active_days_7": 3, "left": left, "last_active": last_active,
    } | overrides  # fmt: skip
    return pl.DataFrame([row | {"week": w, "day": 7 * w} for w in weeks]).with_columns(
        pl.col("left", "last_active").cast(pl.Int64),
        leaves_ever=pl.lit(left is not None),
        leaves_soon=(pl.lit(left, pl.Int64) < pl.col("day") + 28).fill_null(False),
    )


def test_contacts_follow_the_score_within_capacity():
    score = np.array([0.1, 0.9, 0.5, 0.8])
    reachable = np.array([True, True, True, False])
    resting = np.array([False, False, False, False])
    assert plan_week(score, reachable, resting, 2).tolist() == [1, 2]
    assert plan_week(score, reachable, np.array([False, True, False, False]), 5).tolist() == [2, 0]
    assert plan_week(score, reachable, resting, 0).tolist() == []
    with pytest.raises(ValueError):
        plan_week(score, reachable, resting, -1)


def test_every_student_gets_one_status():
    rows = pl.DataFrame({"days_silent": [6, 7, 11, 12], "class_days_silent": [5.0] * 4})
    assert status(rows).tolist() == ["contact", "wait", "wait", "re-engage"]
    normal = rows.with_columns(class_days_silent=pl.lit(0.0))
    assert status(normal).tolist() == ["contact", "re-engage", "re-engage", "re-engage"]


def test_a_late_feed_does_not_make_everyone_look_silent():
    rows = pl.DataFrame({"days_silent": [8, 15], "class_days_silent": [7.0, 7.0]})
    assert not is_reachable(rows).any()
    assert is_reachable(rows, feed_delay=7).tolist() == [True, False]
    assert status(rows, feed_delay=7).tolist() == ["contact", "re-engage"]


def test_new_students_come_before_repeats():
    score = np.array([0.9, 0.8, 0.1])
    everyone, nobody = np.ones(3, bool), np.zeros(3, bool)
    before = np.array([True, False, False])
    assert plan_week(score, everyone, nobody, 2, before).tolist() == [1, 2]
    assert plan_week(score, everyone, nobody, 3, before).tolist() == [1, 2, 0]


def test_repeats_start_only_when_everyone_has_had_a_turn():
    rows = pl.concat([weeks_of(e) for e in range(6)])
    risk = 1 - rows["eid"].to_numpy() / 10
    done = replay(rows, risk, share=1 / 6)  # one contact a week, for ten weeks
    assert done.sort("week")["eid"].to_list() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    old = replay(rows, risk, share=1 / 6, rule=RULES["repeat after 4 weeks"])
    assert old.sort("week")["eid"].to_list() == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]


@pytest.mark.parametrize("rule", RULES.values())
def test_nobody_is_contacted_twice_within_the_cooldown(rule):
    rows = pl.concat([weeks_of(e) for e in range(4)])
    done = replay(rows, np.tile([0.9], rows.height), share=0.25, rule=rule)
    for weeks in done.group_by("eid").agg("week")["week"]:
        assert (np.diff(sorted(weeks)) >= rule.rest_weeks).all()
    assert done.group_by("week").len()["len"].max() == 1


def test_reached_counts_by_hand():
    rows = pl.concat(
        [
            weeks_of(0, left=60, last_active=55),  # contacted on day 14, active again later
            weeks_of(1, left=60, last_active=12, active_days_7=1),  # never comes back
            weeks_of(2, left=16, last_active=15),  # leaves two days after the contact
            weeks_of(3),  # stays
        ]
    ).filter(pl.col("left").is_null() | (pl.col("left") >= pl.col("day")))
    done = replay(rows, np.zeros(rows.height), share=1.0)
    first = done.filter(pl.col("week") == 2).sort("eid")
    assert first["reached_active"].to_list() == [True, True, False, False]
    assert first["reached_before_silence"].to_list() == [True, False, False, False]
    assert leavers(rows).height == 3
    result = summarise([done], rows, draws=10)
    assert np.isclose(result["reached_active"][0], 2 / 3)
    assert np.isclose(result["reached_before_silence"][0], 1 / 3)
