"""The sequence model must be as blind to the future as the other models."""

import numpy as np
import polars as pl
import pytest
from test_no_future_data import DAYS as DECISION_DAYS
from test_no_future_data import delete_future, scramble_future, with_events_on

from early_warning.features import FIRST_ACTIVITY_DAY, MARK_DELAY, add_outcomes, panel
from early_warning.sequence import CHANNELS, DAYS, Sequence, build_network, daily_inputs
from early_warning.splits import DEV, held_out_rows, training_rows


@pytest.mark.parametrize("day", DECISION_DAYS)
@pytest.mark.parametrize("change", [delete_future, scramble_future])
def test_daily_inputs_before_day_t_ignore_the_future(tables, day, change):
    t = with_events_on(tables, day) if day >= 21 else tables
    eids = t.enrolments["eid"].to_numpy()
    past = slice(0, day - FIRST_ACTIVITY_DAY)  # columns for days before T
    before, after = daily_inputs(t, eids), daily_inputs(change(t, day), eids)
    assert np.array_equal(before[:, past], after[:, past])
    assert not np.array_equal(before, after)  # the change itself was real


def test_daily_values_by_hand(tables):
    t, c = tables, {name: i for i, name in enumerate(CHANNELS)}
    x = daily_inputs(t, t.enrolments["eid"].to_numpy())
    s = t.submissions.filter(~pl.col("banked")).row(0, named=True)
    row = t.enrolments["eid"].index_of(s["eid"])
    on = s["submitted"] - FIRST_ACTIVITY_DAY
    assert x[row, on, c["handed_in"]] == 1 and x[row, on, c["mark_returned"]] == 0
    assert x[row, on + MARK_DELAY, c["mark"]] == pytest.approx((s["score"] - 75) / 25)
    assert x[:, :, c["active"]].max() == 1 and x[:, :, c["class_active"]].max() <= 1


def test_network_output_for_day_t_ignores_later_days():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    network = build_network(16, 0.0).eval()
    x = torch.rand(3, DAYS, len(CHANNELS))
    student, step, static = torch.arange(3), torch.tensor([40, 80, 120]), torch.rand(3, 4)
    changed = x.clone()
    for i, last in enumerate(step):
        changed[i, last + 1 :] = 9.0
    with torch.no_grad():
        first, second = (network(v, student, step, static) for v in (x, changed))
        changed[0, 40] = 9.0  # the last day it may read does matter
        third = network(changed, student, step, static)
    assert torch.equal(first, second) and third[0] != first[0]


def test_trained_predictions_ignore_the_future(tables):
    """End to end: train, then change everything from day T on and predict day T again."""
    pytest.importorskip("torch")
    day = 98
    rows = add_outcomes(panel(tables), tables)
    model = Sequence(tables, seed=0, hidden=8, epochs=1).fit(training_rows(rows, DEV[0]))
    now = held_out_rows(rows, DEV[0]).filter(pl.col("day") == day)
    before = model.predict(now)
    for change in (delete_future, scramble_future):
        model.t = change(tables, day)
        assert np.allclose(model.predict(now), before, atol=1e-6)
    model.t = delete_future(tables, day - 10)
    assert not np.allclose(model.predict(now), before, atol=1e-6)


def test_predictions_keep_the_row_order(tables):
    pytest.importorskip("torch")
    rows = add_outcomes(panel(tables), tables)
    model = Sequence(tables, seed=0, hidden=8, epochs=1).fit(training_rows(rows, DEV[0]))
    test = held_out_rows(rows, DEV[0])
    mixed = np.random.default_rng(0).permutation(test.height)
    assert np.allclose(model.predict(test[mixed]), model.predict(test)[mixed], atol=1e-5)


def test_comparison_uses_the_same_measures_as_the_main_evaluation(tables):
    pytest.importorskip("torch")
    from early_warning.compare_sequence import MEASURES, SEQUENCE, compare

    models = compare(tables, DEV[1], seeds=(0, 1), hidden=8, epochs=1)["models"]
    assert all(set(m) == set(MEASURES) for m in models.values())
    assert len(models[SEQUENCE]["auc"]["seeds"]) == 2
