import zipfile

import polars as pl
import pytest

from early_warning import data


def test_outcomes_are_kept_out_of_the_enrolment_table(tables):
    assert not {"left", "final_result", "date_unregistration"} & set(tables.enrolments.columns)


def test_undated_withdrawals_are_dropped(raw):
    leaver = raw["studentInfo"].filter(pl.col("final_result") == "Withdrawn").row(0, named=True)
    same = pl.all_horizontal(pl.col(k) == leaver[k] for k in data.KEY)
    reg = raw["studentRegistration"].with_columns(
        date_unregistration=pl.when(same).then(None).otherwise("date_unregistration")
    )
    before = data.build_tables(raw).enrolments.height
    assert data.build_tables({**raw, "studentRegistration": reg}).enrolments.height == before - 1


def test_a_student_on_two_courses_gets_two_enrolments(raw):
    first = raw["studentInfo"].row(0, named=True)
    in_a = pl.all_horizontal(pl.col(k) == first[k] for k in data.KEY)
    copies = {
        t: pl.concat([raw[t], raw[t].filter(in_a).with_columns(code_module=pl.lit("BBB"))])
        for t in ("studentInfo", "studentRegistration")
    }
    t = data.build_tables({**raw, **copies})
    mine = t.enrolments.filter(
        (pl.col("student") == first["id_student"]) & (pl.col("run") == first["code_presentation"])
    )
    assert mine.height == 2
    # Work done on course AAA stays with the AAA enrolment.
    bbb = mine.filter(pl.col("module") == "BBB")["eid"].item()
    assert t.submissions.filter(pl.col("eid") == bbb).height == 0
    assert t.activity.filter(pl.col("eid") == bbb).height == 0


def test_a_corrupt_download_is_rejected(tmp_path):
    with zipfile.ZipFile(tmp_path / "oulad.zip", "w") as z:
        z.writestr("courses.csv", "not the real file")
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(tmp_path)
