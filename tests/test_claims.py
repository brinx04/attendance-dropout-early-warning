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
women, men = (groups["gender"]["groups"][g] for g in "FM")
able, disabled = (groups["disability"]["groups"][g] for g in "NY")
low, high = (f"{100 * reach[PLANNER][k]:.0f}%" for k in ("low", "high"))

CLAIMS = {
    "README.md": [
        f"it reached {value(reach[PLANNER])}% of leavers",
        f"(95% interval {low} to {high})",
        f"at random reached {value(reach['random, active only'])}%",
        f"{value(random_gap, 1)} points more leavers reached ({span(random_gap)})",
        f"only {value(risk_gap, 1)} points more ({span(risk_gap)})",
        f"the gain was {gain(DEV_J)} and {gain(DEV_B)} points",
        f"{value(at_2[PLANNER]['left_within_28_days'])}% of contacts left within 28 days, "
        f"against {value(at_2['risk, all enrolled']['left_within_28_days'])}%",
        f"About {100 * (1 - at_2[PLANNER]['left_ever']['value']):.0f}% of contacted students",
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
        f"it reached {value(reach[PLANNER])}% against {value(reach['random, active only'])}%"
    ],
}


@pytest.mark.parametrize(("file", "claim"), [(f, c) for f, cs in CLAIMS.items() for c in cs])
def test_quoted_number_matches_the_results(file, claim):
    text = re.sub(r"\s+", " ", (ROOT / file).read_text(encoding="utf-8"))
    assert claim in text
