"""Numbers quoted in the README, model card and demo must match results/*.json."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FINAL, DEV_J, DEV_B = (
    json.loads((ROOT / f"results/{n}.json").read_text(encoding="utf-8"))
    for n in ("final-2014J", "dev-2013J", "dev-2014B")
)
SHIPPED = "logistic (own signals)"
PLANNER = "risk, active only (planner)"
at_2 = FINAL["planner"]["capacity"]["0.02"]
weekly = FINAL["weekly"]["all weeks"]["models"][SHIPPED]
groups = FINAL["fairness"]
calibration = FINAL["calibration"][SHIPPED]


def value(d, digits=0):
    return f"{100 * d['value']:.{digits}f}"


def span(d, digits=1, scale=100):
    return " to ".join(f"{scale * d[k]:.{digits}f}" for k in ("low", "high"))


def full(d, digits=1, scale=100, unit="%"):
    return f"{scale * d['value']:.{digits}f}{unit} ({span(d, digits, scale)})"


def gain(result):
    all_enrolled = result["planner"]["capacity"]["0.02"]["risk, all enrolled"]
    return value(all_enrolled["planner_minus_this"], 1)


reach = {k: v["reached_before_silence"] for k, v in at_2.items()}
random_gap = at_2["random, active only"]["planner_minus_this"]
risk_gap = at_2["risk, all enrolled"]["planner_minus_this"]
behind = {"value": -risk_gap["value"], "low": -risk_gap["high"], "high": -risk_gap["low"]}
boosted_gap = at_2["boosted trees, active only"]["planner_minus_this"]
old, new = (FINAL["planner"]["rules"][k] for k in ("repeat after 4 weeks", "new students first"))
women, men = (groups["gender"]["groups"][g] for g in "FM")
able, disabled = (groups["disability"]["groups"][g] for g in "NY")
low, high = (f"{100 * reach[PLANNER][k]:.0f}%" for k in ("low", "high"))
leak = FINAL["leakage"]
kept = leak["students who already left are kept"]

CLAIMS = {
    "README.md": [
        f"it reached {value(reach[PLANNER])}% of leavers",
        f"(95% interval {low} to {high})",
        f"at random reached {value(reach['random, active only'])}%",
        f"{value(random_gap, 1)} points more leavers reached ({span(random_gap)})",
        f"reached {value(reach['risk, all enrolled'])}%, which is {value(behind, 1)} points more "
        f"than the planner ({span(behind)})",
        f"the planner was ahead by {gain(DEV_J)} and {gain(DEV_B)} points",
        f"gave {value(old['planner'])}% on 2014J",
        f"reached {-100 * boosted_gap['value']:.1f} points more leavers on 2014J",
        f"rose from {value(old['random'])}% to {value(new['random'])}%",
        f"{value(new['left_within_28_days'])}% of contacts left within 28 days, "
        f"against {value(old['left_within_28_days'])}%",
        f"about {100 * (1 - at_2[PLANNER]['left_ever']['value']):.0f}% of contacted students",
        f"({value(women['recall'])}% against {value(men['recall'])}%",
        f"included here. It reached {value(reach['course average, active only'])}%",
        f"finds {value(FINAL['leakage']['honest']['precision_top_10'])}% leavers",
        "look like "
        + value(FINAL["leakage"]["students who already left are kept"]["precision_top_10"]),
    ],
    "docs/MODEL_CARD.md": [
        f"{FINAL['split']['training_student_weeks']:,} student-weeks",
        full(weekly["recall"]),
        full(weekly["precision"]),
        full(reach[PLANNER]),
        f"reached {value(behind, 1)} points more leavers",
        full(calibration["ece"], 4, 1, ""),
        full(calibration["observed_per_predicted"], 2, 1, ""),
        f"only {DEV_J['calibration'][SHIPPED]['observed_per_predicted']['value']:.2f} leavers",
        f"{value(groups['gender']['largest_recall_gap'], 1)} points "
        f"({span(groups['gender']['largest_recall_gap'])})",
        *(
            f"| {g['leavers']:,} | {full(g['recall'])} | "
            f"{full(g['observed_per_predicted'], 2, 1, '')} |"
            for g in (women, men, able, disabled)
        ),
    ],
    "site/index.html": [
        f"reached <strong>{value(reach[PLANNER])}%</strong> of future leavers",
        f"<b>{value(reach[PLANNER])}%</b>",
        f"<b>{value(reach['random, active only'])}%</b>",
        f"silent or not, reached {value(reach['risk, all enrolled'])}%",
        f"<strong>{value(leak['honest']['precision_top_10'])} of every 100</strong>",
    ],
    "site/app.js": [
        f"honest: {{ left: {value(leak['honest']['precision_top_10'])}, gone: 0,",
        f"left: {value(kept['precision_top_10'])}, gone: {100 * kept['already_left_top_10']:.0f},",
        f"but {100 * kept['already_left_top_10']:.0f} of them (grey) had already gone",
    ],
    "site/style.css": [
        f".w-reach {{ width: {80 * reach[PLANNER]['value']:.0f}%; }}",
        f".w-random {{ width: {80 * reach['random, active only']['value']:.0f}%; }}",
    ],
}


@pytest.mark.parametrize(("file", "claim"), [(f, c) for f, cs in CLAIMS.items() for c in cs])
def test_quoted_number_matches_the_results(file, claim):
    text = re.sub(r"\s+", " ", (ROOT / file).read_text(encoding="utf-8"))
    assert claim in text
