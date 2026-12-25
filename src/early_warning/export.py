"""Save the shipped model as JSON, and one past course as data for the demo page."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from early_warning.data import Tables, load
from early_warning.features import BASIC, add_outcomes, panel
from early_warning.models import SEED, Logistic
from early_warning.planner import status
from early_warning.reasons import explain
from early_warning.splits import FINAL, held_out_rows, training_rows

MODEL = Path("model/risk_model.json")
REPLAY = Path("site/replay.json")
DEMO_COURSE = "EEE"
CODES = {"contact": "c", "wait": "w", "re-engage": "r"}


def replay_data(rows: pl.DataFrame, model: Logistic) -> dict:
    """One course, week by week, with new ids and no personal details.

    Weekly lists are sorted by risk, so the page needs no scoring of its own.
    """
    eids = rows["eid"].unique().sort()
    shuffled = np.random.default_rng(SEED).permutation(eids.to_numpy())
    index = {int(e): i for i, e in enumerate(shuffled)}
    people = {r["eid"]: r for r in rows.unique("eid").iter_rows(named=True)}
    reasons, weeks = {}, []
    for (week,), now in rows.sort("week", "eid").group_by("week", maintain_order=True):
        p = model.predict(now)
        order = np.argsort(-p, kind="stable")
        why = explain(model, now)
        state = status(now)
        weeks.append(
            {
                "week": week,
                "students": [index[e] for e in now["eid"].to_numpy()[order].tolist()],
                "risk": [round(1000 * float(p[i])) for i in order],  # per thousand
                "status": "".join(CODES[state[i]] for i in order),
                "why": [[reasons.setdefault(t, len(reasons)) for t in why[i]] for i in order],
            }
        )
    return {
        "course": f"{rows['module'][0]} {rows['run'][0]}",
        "left": [people[int(e)]["left"] for e in shuffled],
        "last_active": [people[int(e)]["last_active"] for e in shuffled],
        "reasons": list(reasons),
        "weeks": weeks,
    }


def fit_shipped(t: Tables) -> tuple[Logistic, pl.DataFrame]:
    """The model scored on 2014J, and the 2014J rows. It is not refitted on 2014J."""
    rows = add_outcomes(panel(t), t)
    return Logistic(BASIC).fit(training_rows(rows, FINAL)), held_out_rows(rows, FINAL)


def rounded(value):
    """Ten significant digits. Beyond that, results depend on how many threads did the sums."""
    if isinstance(value, float):
        return float(f"{value:.10g}")
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return [rounded(v) for v in value] if isinstance(value, list | tuple) else value


def write_json(path: Path, value: dict, **options) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, **options) + "\n", encoding="utf-8", newline="\n")
    return path


def export() -> list[Path]:
    model, test = fit_shipped(load())
    about = {"trained_on": FINAL.train, "target": "leaves within 28 days", **model.to_dict()}
    course = test.filter(pl.col("module") == DEMO_COURSE)
    return [
        write_json(MODEL, rounded(about), indent=1),
        write_json(REPLAY, replay_data(course, model), separators=(",", ":")),
    ]
