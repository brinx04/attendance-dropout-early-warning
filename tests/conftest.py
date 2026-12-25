"""A small made-up data set with the same tables and quirks as OULAD."""

import numpy as np
import polars as pl
import pytest

from early_warning.data import build_tables

RUNS = ["2013B", "2013J", "2014B", "2014J"]


def make_raw(per_course: int = 60, seed: int = 0) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    info, reg, vle, subs, assess = [], [], [], [], []
    aid = 0
    for r, run in enumerate(RUNS):
        for module in ("AAA", "BBB"):
            due = [20, 50, 90, 140]
            ids = list(range(aid, aid + len(due)))
            aid += len(due)
            for i, d in zip(ids, due, strict=True):
                assess.append((module, run, i, "TMA", d, 25.0))
            for s in range(per_course):
                # Some people come back in the next run, as in OULAD.
                student = 1000 * r + s if s > 5 else 1000 * max(r - 1, 0) + s
                student += 100_000 * (module == "BBB")
                risk = rng.random()
                left = int(rng.integers(5, 200)) if risk > 0.6 else None
                quit_day = (left - int(rng.integers(0, 40))) if left else 230
                info.append(
                    (
                        module,
                        run,
                        student,
                        "MF"[s % 2],
                        "0-10%" if s % 3 else "10-20",
                        "0-35" if s % 4 else "35-55",
                        0,
                        60,
                        "NY"[s % 5 == 0],
                        "Withdrawn" if left else "Pass",
                    )
                )
                reg.append((module, run, student, -30, left))
                for day in range(-5, max(quit_day, -4)):
                    if rng.random() < 0.7 - 0.4 * risk:
                        vle.append((module, run, student, 1, day, int(rng.integers(1, 40))))
                for i, d in zip(ids, due, strict=True):
                    if d < quit_day and rng.random() < 1 - risk / 2:
                        when = d + int(rng.integers(-3, 4))
                        subs.append((i, student, when, 0, int(rng.integers(30, 100))))
    key = ["code_module", "code_presentation"]

    def frame(rows, cols):
        return pl.DataFrame(rows, schema=cols, orient="row", infer_schema_length=None)

    return {
        "studentInfo": frame(info, [*key, "id_student", "gender", "imd_band", "age_band",
                                    "num_of_prev_attempts", "studied_credits", "disability",
                                    "final_result"]),
        "studentRegistration": frame(reg, [*key, "id_student", "date_registration",
                                           "date_unregistration"]),
        "studentVle": frame(vle, [*key, "id_student", "id_site", "date", "sum_click"]),
        "studentAssessment": frame(subs, ["id_assessment", "id_student", "date_submitted",
                                          "is_banked", "score"]),
        "assessments": frame(assess, [*key, "id_assessment", "assessment_type", "date",
                                      "weight"]),
    }  # fmt: skip


@pytest.fixture(scope="session")
def raw():
    return make_raw()


@pytest.fixture(scope="session")
def tables(raw):
    return build_tables(raw)
