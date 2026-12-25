import json

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from early_warning.api import app
from early_warning.export import fit_shipped
from early_warning.features import features_as_of
from early_warning.models import Logistic
from early_warning.planner import status


@pytest.fixture(scope="module")
def model(tables):
    return fit_shipped(tables)[0]


@pytest.fixture(scope="module")
def client(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "m.json"
    path.write_text(json.dumps(model.to_dict()))
    with pytest.MonkeyPatch.context() as m:
        m.setenv("MODEL_PATH", str(path))
        with TestClient(app) as c:
            yield c


def as_request(rows: pl.DataFrame, capacity: int = 10) -> dict:
    """The same class as the batch pipeline, in the form the service takes."""
    day = 7 * rows["week"][0]
    return {
        "week": rows["week"][0],
        "capacity": capacity,
        "students": [
            {
                "id": str(r["eid"]), "course": r["module"],
                "days_without_activity": None if r["never_active"] else r["days_silent"],
                "active_days_last_7": r["active_days_7"],
                "active_days_last_28": r["active_days_28"],
                "active_days_since_start": round(r["active_share"] * day),
                "clicks_last_7": round(np.expm1(r["clicks_7"])),
                "clicks_last_28": round(np.expm1(r["clicks_28"])),
                "assessments_due": r["due"], "assessments_missed": r["missed"],
                "assessments_late": round(r["late_share"] * max(r["due"], 1)),
                "missed_latest": bool(r["missed_latest"]), "average_mark": r["mean_score"],
                "registered_days_before_start": r["registered_early"],
                "previous_attempts": r["previous_attempts"], "credits": r["credits"],
            }
            for r in rows.iter_rows(named=True)
        ],
    }  # fmt: skip


def test_the_service_agrees_with_the_batch_pipeline(client, tables, model):
    rows = features_as_of(tables, 98).filter(pl.col("run") == "2014J")
    out = client.post("/plan", json=as_request(rows, capacity=1000)).json()
    risk = dict(zip(rows["eid"].cast(pl.String), model.predict(rows), strict=True))
    assert len(out["contact"]) + len(out["re_engage"]) + len(out["wait"]) == rows.height
    for s in out["contact"] + out["re_engage"]:
        assert s["risk"] == pytest.approx(risk[s["id"]], abs=5.1e-5)
    state = dict(zip(rows["eid"].cast(pl.String), status(rows), strict=True))
    assert {state[s["id"]] for s in out["contact"]} == {"contact"}
    assert [s["risk"] for s in out["contact"]] == sorted(
        (s["risk"] for s in out["contact"]), reverse=True
    )


def test_capacity_and_recent_contacts(client, tables):
    body = as_request(features_as_of(tables, 56).filter(pl.col("run") == "2014J"), capacity=3)
    first = [s["id"] for s in client.post("/plan", json=body).json()["contact"]]
    assert len(first) == 3
    for s in body["students"]:
        s["contacted_in_last_4_weeks"] = s["id"] in first
    second = [s["id"] for s in client.post("/plan", json=body).json()["contact"]]
    assert len(second) == 3 and not set(first) & set(second)
    for s in body["students"]:
        s["contacted_in_last_4_weeks"] = False
        s["contacted_before"] = s["id"] in first
    assert [s["id"] for s in client.post("/plan", json=body).json()["contact"]] == second


@pytest.mark.parametrize(
    "change",
    [
        {"days_without_activity": -1},
        {"active_days_last_7": 8},
        {"assessments_missed": 5, "assessments_due": 1},
        {"days_without_activity": 30, "active_days_last_7": 2, "active_days_last_28": 5},
        {"gender": "F"},
        {"average_mark": 101},
    ],
)
def test_bad_students_are_rejected(client, tables, change):
    body = as_request(features_as_of(tables, 56).head(2))
    body["students"][0] |= change
    assert client.post("/plan", json=body).status_code == 422


def test_bad_requests_are_rejected(client, tables):
    good = as_request(features_as_of(tables, 56).head(2))
    twice = good | {"students": [good["students"][0]] * 2}
    for body in (good | {"week": 1}, good | {"capacity": -1}, good | {"students": []}, twice):
        assert client.post("/plan", json=body).status_code == 422
    assert client.get("/health").json() == {"status": "ok"}


def test_the_saved_model_predicts_the_same(model, tables):
    rows = features_as_of(tables, 56)
    again = Logistic.from_dict(json.loads(json.dumps(model.to_dict())))
    assert np.array_equal(again.predict(rows), model.predict(rows))
