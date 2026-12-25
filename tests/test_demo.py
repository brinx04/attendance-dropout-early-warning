"""The demo page plans in JavaScript. Run that code and compare it with the Python planner."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from early_warning.export import fit_shipped, replay_data
from early_warning.features import GROUPS
from early_warning.planner import CONTACT, plan_week, status

SITE = Path(__file__).parents[1] / "site"
SCRIPT = """
import { readFileSync } from "node:fs";
const { planTerm, reachedBeforeSilence, randomReach } = await import(process.argv[1]);
const { replay, capacity } = JSON.parse(readFileSync(0, "utf8"));
const plan = planTerm(replay, capacity);
console.log(JSON.stringify({
  contacts: plan.map((w, k) => w.rows.map((i) => replay.weeks[k].students[i])),
  reached: [...reachedBeforeSilence(replay, plan)].sort((a, b) => a - b),
  random: randomReach(replay, capacity, 5),
}));
"""


@pytest.fixture(scope="module")
def course(tables):
    model, rows = fit_shipped(tables)
    rows = rows.filter(pl.col("module") == "AAA").sort("week", "eid")
    return rows, model, replay_data(rows, model, tables.activity)


def python_plan(rows, score, capacity):
    last, contacts, reached = {}, [], set()
    state = status(rows)
    for (week,), at in rows.with_row_index("i").group_by("week", maintain_order=True):
        i = at["i"].to_numpy()
        eids = at["eid"].to_list()
        resting = np.array([week - last.get(e, -99) < 4 for e in eids])
        before = np.array([e in last for e in eids])
        chosen = plan_week(score[i], state[i] == CONTACT, resting, capacity, before)
        contacts.append([eids[c] for c in chosen])
        last |= dict.fromkeys(contacts[-1], week)
        for c in chosen:
            r = at.row(int(c), named=True)
            if r["left"] and r["left"] - r["day"] >= 7 and (r["last_active"] or -99) >= r["day"]:
                reached.add(r["eid"])
    return contacts, reached


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("capacity", [1, 3, 10])
def test_the_page_makes_the_same_plan(course, capacity):
    rows, model, data = course
    run = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, (SITE / "plan.js").as_uri()],
        input=json.dumps({"replay": data, "capacity": capacity}),
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    page = json.loads(run.stdout)
    contacts, reached = python_plan(rows, model.predict(rows), capacity)
    # The page uses new ids, so match them through the weekly lists.
    ids = {}
    for week, now in enumerate(rows.partition_by("week", maintain_order=True)):
        order = np.argsort(-model.predict(now), kind="stable")
        ids |= dict(zip(data["weeks"][week]["students"], now["eid"].to_numpy()[order], strict=True))
    assert [[ids[s] for s in w] for w in page["contacts"]] == contacts
    assert {ids[s] for s in page["reached"]} == reached
    assert 0 <= page["random"] <= 1


def test_demo_data_holds_no_original_ids_or_personal_details(course):
    rows, _, data = course
    assert set(data) == {
        "course", "left", "last_active", "active_days", "reasons", "weeks"
    }  # fmt: skip
    assert set(data["weeks"][0]) == {"week", "students", "risk", "status", "why"}
    assert len(data["left"]) == rows["eid"].n_unique()
    assert not set(GROUPS) & set(json.dumps(data["reasons"]).split())


def test_published_demo_data_matches_the_page():
    data = json.loads((SITE / "replay.json").read_text(encoding="utf-8"))
    n = len(data["left"])
    assert len(data["active_days"]) == n and set("".join(data["active_days"])) <= set("01234567")
    for left, last, active in zip(
        data["left"], data["last_active"], data["active_days"], strict=True
    ):
        if left is not None and last is not None and last >= 0:
            assert active[last // 7] != "0"  # the strip and the outcome tell the same story
    for w in data["weeks"]:
        assert len(w["students"]) == len(w["risk"]) == len(w["status"]) == len(w["why"])
        assert set(w["status"]) <= set("cwr") and max(w["students"]) < n
        assert w["risk"] == sorted(w["risk"], reverse=True)
