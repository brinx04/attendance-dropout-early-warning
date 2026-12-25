import json

import numpy as np
import polars as pl
import pytest

from early_warning import evaluate as ev
from early_warning.splits import DEV


@pytest.fixture(scope="module")
def result(tables):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(ev, "DRAWS", 20)
        m.setattr(ev, "RANDOM_REPEATS", 2)
        m.setattr(ev, "MIN_GROUP_LEAVERS", 1)
        return ev.measure(tables, DEV[1])


def test_every_section_runs_and_saves_as_json(result):
    json.dumps(result)
    assert {"weekly", "calibration", "planner", "leakage", "stress", "fairness"} <= set(result)


def test_the_final_run_is_not_read_during_development(tables, result):
    """Corrupting 2014J must not change a development result."""
    final = tables.enrolments.filter(pl.col("run") == "2014J")["eid"].implode()
    changed = ev.replace(
        tables,
        activity=tables.activity.with_columns(
            clicks=pl.when(pl.col("eid").is_in(final)).then(1).otherwise("clicks")
        ),
        exits=tables.exits.filter(~pl.col("eid").is_in(final)),
    )
    with pytest.MonkeyPatch.context() as m:
        m.setattr(ev, "DRAWS", 20)
        m.setattr(ev, "RANDOM_REPEATS", 2)
        m.setattr(ev, "MIN_GROUP_LEAVERS", 1)
        again = ev.measure(changed, DEV[1])
    # Compared as text, because tiny resamples can hold NaN, which never equals itself.
    assert json.dumps(again) == json.dumps(result)


def test_keeping_departed_students_adds_easy_positives(result):
    leak = result["leakage"]
    kept = leak["students who already left are kept"]
    assert kept["test_students"] > leak["honest"]["test_students"]
    assert kept["withdraw_rate"] > leak["honest"]["withdraw_rate"]


def test_an_unadjusted_late_feed_leaves_nobody_to_contact(result):
    stress = result["stress"]
    assert stress["activity 7 days late, not adjusted"]["contacts_made"] == 0
    assert stress["activity 7 days late, adjusted"]["contacts_made"] > 0


def test_group_leavers_add_up(result):
    total = result["planner"]["leavers"]
    for g in result["fairness"].values():
        assert sum(v["leavers"] for v in g["groups"].values()) == total
        assert np.isfinite(g["largest_recall_gap"]["value"])
