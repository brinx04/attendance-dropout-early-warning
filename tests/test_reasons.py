import re

import polars as pl
import pytest

from early_warning.features import BASIC, GROUPS, add_outcomes, panel
from early_warning.models import Logistic
from early_warning.reasons import SIGNALS, explain, sentence
from early_warning.splits import FINAL, held_out_rows, training_rows


@pytest.fixture(scope="module")
def explained(tables):
    rows = add_outcomes(panel(tables), tables)
    test = held_out_rows(rows, FINAL)
    model = Logistic(BASIC).fit(training_rows(rows, FINAL))
    return test, explain(model, test), model


def test_one_to_three_reasons_each(explained):
    rows, reasons, _ = explained
    assert len(reasons) == rows.height
    assert all(1 <= len(r) <= 3 and len(set(r)) == len(r) for r in reasons)


def test_no_causal_words_and_no_personal_groups(explained):
    text = " ".join(t for r in explained[1] for t in r).lower()
    assert not re.search(r"\b(because|cause[sd]?|due to|leads? to|will)\b", text)
    used = {c for columns in SIGNALS.values() for c in columns}
    assert used <= set(BASIC) and not used & set(GROUPS)


def test_a_signal_no_worse_than_classmates_is_not_shown():
    r = {"never_active": 0, "days_silent": 8, "class_days_silent": 2.0}
    assert sentence("silence", r) == "8 days without activity (classmates: 2)"
    assert sentence("silence", r | {"class_days_silent": 7.0}) is None


def test_reasons_do_not_use_the_outcome(explained):
    rows, reasons, model = explained
    outcomes = ["left", "last_active", "leaves_soon", "leaves_ever"]
    assert explain(model, rows.drop(outcomes)) == reasons
