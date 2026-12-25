import numpy as np
import polars as pl
import pytest

from early_warning.features import BASIC, RELATIVE, add_outcomes, panel
from early_warning.models import CourseAverage, Logistic
from early_warning.splits import DEV, FINAL, HORIZON, STARTS, Split, held_out_rows, training_rows


@pytest.fixture(scope="module")
def rows(tables):
    return add_outcomes(panel(tables), tables)


def test_training_outcomes_were_known_when_the_test_run_began(rows):
    for split in (*DEV, FINAL):
        train = training_rows(rows, split)
        for run in split.train:
            last = train.filter(pl.col("run") == run)["day"].max()
            assert last + HORIZON <= (STARTS[split.test] - STARTS[run]).days
    # 2013J overlaps 2014B, so only its first weeks can be used there.
    assert training_rows(rows, DEV[1]).filter(pl.col("run") == "2013J")["day"].max() < 100


def test_a_later_run_cannot_be_used_for_training(rows):
    with pytest.raises(ValueError, match="before"):
        training_rows(rows, Split("wrong", ("2014J",), "2014B"))


def test_course_average_falls_back_for_a_new_course(rows):
    train = training_rows(rows, FINAL)
    average = CourseAverage().fit(train)
    new = held_out_rows(rows, FINAL).head(5).with_columns(module=pl.lit("ZZZ"))
    expected = [average.blocks[w // 4] for w in new["week"]]
    assert average.predict(new).tolist() == expected


def test_logistic_predictions_equal_intercept_plus_contributions(rows):
    model = Logistic(BASIC + RELATIVE).fit(training_rows(rows, FINAL))
    test = held_out_rows(rows, FINAL)
    p = model.predict(test)
    odds = model.contributions(test).sum(axis=1) + model.intercept
    assert np.allclose(np.log(p / (1 - p)), odds) and np.isfinite(p).all()
