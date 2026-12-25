from dataclasses import replace

import polars as pl

from early_warning.data import Tables
from early_warning.features import BASIC, GROUPS, RELATIVE, add_outcomes, features_as_of


def tiny() -> Tables:
    """Two students on one course, small enough to check by hand."""
    who = {
        "eid": [0, 1], "student": [10, 11], "module": ["AAA"] * 2, "run": ["2013B"] * 2,
        "registered": [-10, None], "previous_attempts": [0, 1], "credits": [60, 60],
        "gender": ["F", "M"], "age_band": ["0-35"] * 2, "disability": ["N"] * 2,
        "imd_band": [None, "10-20"],
    }  # fmt: skip
    return Tables(
        enrolments=pl.DataFrame(who),
        exits=pl.DataFrame({"eid": [0], "left": [40]}),
        activity=pl.DataFrame(
            {"eid": [0, 0, 0, 0], "day": [-3, 2, 15, 20], "clicks": [5, 1, 2, 3]}
        ),
        submissions=pl.DataFrame(
            {
                "eid": [0, 0],
                "id_assessment": [1, 2],
                "submitted": [-1, 13],
                "banked": [True, False],
                "score": [80, 50],
            }
        ),
        assessments=pl.DataFrame(
            {
                "id_assessment": [1, 2, 3],
                "weight": [10.0] * 3,
                "module": ["AAA"] * 3,
                "run": ["2013B"] * 3,
                "due": [5, 12, None],
            }
        ),
    )


def test_values_by_hand():
    a, b = features_as_of(tiny(), 21).rows(named=True)
    assert a["days_silent"] == 0 and a["active_days_7"] == 2 and a["active_days_28"] == 4
    assert abs(a["active_share"] - 3 / 21) < 1e-12
    # The undated exam is not due. The banked piece counts as done, and the other was late.
    assert (a["due"], a["missed"], a["late_share"]) == (2, 0, 0.5)
    assert a["mean_score"] == 80  # the mark for day 13 is not back until day 28
    assert features_as_of(tiny(), 28)["mean_score"][0] == 65
    assert b["never_active"] == 1 and b["days_silent"] == 21 + 25
    assert (a["missed_share"], b["missed_share"]) == (0, 1)
    assert (b["due"], b["missed"], b["missed_latest"], b["mean_score"]) == (2, 2, 1, None)
    assert a["days_silent_rank"] == 0.25 and b["days_silent_rank"] == 0.75


def test_outcomes_by_hand():
    t = tiny()
    day14 = add_outcomes(features_as_of(t, 7), t)
    day21 = add_outcomes(features_as_of(t, 21), t)
    assert day14["leaves_soon"].to_list() == [False, False]  # day 40 is outside [7, 35)
    assert day21["leaves_soon"].to_list() == [True, False]
    assert day21["last_active"].to_list() == [20, None]


def test_inputs_do_not_give_away_the_course(tables):
    """An input shared by a whole class identifies the course and year, not the student."""
    # Give one course fewer assessments, so a raw count would tell the courses apart.
    dropped = tables.assessments.filter(pl.col("module") == "BBB", pl.col("due") == 50)
    uneven = replace(
        tables,
        assessments=tables.assessments.join(dropped, on="id_assessment", how="anti"),
    )
    rows = features_as_of(uneven, 98)
    for column in BASIC + RELATIVE:
        per_class = rows.group_by("module", "run").agg(pl.col(column).n_unique())[column]
        constant_everywhere = rows[column].n_unique() == 1  # fixed in the small test data
        assert constant_everywhere or per_class.max() > 1, column


def test_group_columns_are_not_inputs():
    assert not set(GROUPS) & set(BASIC + RELATIVE)
