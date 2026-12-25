"""Turn results/*.json into docs/RESULTS.md and the two README charts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from early_warning.evaluate import CAPACITY, PLANNER, RESULTS, SHIPPED

DOCS = Path("docs")
BLUE, GREY, INK, MUTED, GRID = "#257de0", "#c2c2c2", "#191919", "#666666", "#e7e7e7"

LEAKAGE_LABELS = {
    "honest": "None: scored as staff would use it",
    "random split": "Random split instead of a later course run",
    "students who already left are kept": "Students who already left are kept",
    "whole-term totals as inputs": "Whole-term totals used as inputs",
    "all three mistakes": "All three mistakes",
}


def pct(d: dict, digits: int = 1) -> str:
    v, low, high = (100 * d[k] for k in ("value", "low", "high"))
    return f"{v:.{digits}f}% ({low:.{digits}f} to {high:.{digits}f})"


def num(d: dict, digits: int = 3) -> str:
    return f"{d['value']:.{digits}f} ({d['low']:.{digits}f} to {d['high']:.{digits}f})"


def points(d: dict) -> str:
    v, low, high = (100 * d[k] for k in ("value", "low", "high"))
    return f"{v:+.1f} ({low:+.1f} to {high:+.1f})"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def draw_bars(path: Path, title: str, subtitle: str, bars: list[tuple], limit: float) -> None:
    """Horizontal bars with 95% intervals. Each bar is (label, interval, highlighted)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 0.62 * len(bars) + 1.5), dpi=160)
    for i, (_, d, strong) in enumerate(bars):
        value, low, high = (100 * d[k] for k in ("value", "low", "high"))
        ax.barh(i, value, height=0.52, color=BLUE if strong else GREY)
        ax.plot([low, high], [i, i], color=INK, lw=1.2, solid_capstyle="butt")
        weight = "bold" if strong else "normal"
        ax.text(high + limit * 0.015, i, f"{value:.0f}%", va="center", color=INK, weight=weight)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.tick_params(length=0, labelcolor=MUTED, axis="x")
    ax.tick_params(length=0, axis="y")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(GREY)
    top = 1 - 0.18 / fig.get_figheight()
    fig.text(0.012, top, title, size=13, weight="bold", color=INK, va="top")
    fig.text(0.012, top - 0.3 / fig.get_figheight(), subtitle, size=9.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / fig.get_figheight()))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def charts(final: dict) -> None:
    run = final["split"]["test"]
    draw_bars(
        DOCS / "img/leakage.png",
        "The same model looks far better when the evaluation is wrong",
        f"Share of the 10% flagged on day 56 who withdrew, {run}. Lines: 95% intervals.",
        [
            (LEAKAGE_LABELS[k], v["precision_top_10"], k == "honest")
            for k, v in final["leakage"].items()
        ],
        110,
    )
    reach = final["planner"]["capacity"][str(CAPACITY)]
    order = sorted(reach, key=lambda k: -reach[k]["reached_before_silence"]["value"])
    draw_bars(
        DOCS / "img/planner.png",
        "Who gets reached before going silent",
        f"Share of {run} leavers contacted in time and active again afterwards, with "
        f"{CAPACITY:.0%} of students contacted a week.",
        [(k[0].upper() + k[1:], reach[k]["reached_before_silence"], k == PLANNER) for k in order],
        50,
    )


def weekly_section(r: dict) -> str:
    rows = []
    for label, block in r["weekly"].items():
        for name, m in block["models"].items():
            rows.append(
                [label.capitalize(), name + (" **(shipped)**" if name == SHIPPED else ""),
                 pct(m["precision"]), pct(m["recall"]), num(m["auprc"]),
                 "" if name == SHIPPED else num(m["auprc_minus_shipped"])]
            )  # fmt: skip
    head = ["When", "Score", "Precision, top 10%", "Recall, top 10%", "Average precision",
            "Difference to shipped"]  # fmt: skip
    return table(head, rows)


def planner_section(r: dict) -> str:
    rows = []
    for share, block in r["planner"]["capacity"].items():
        for name, m in block.items():
            rows.append(
                [f"{float(share):.0%}", name, f"{m['contacts']['value']:,.0f}",
                 pct(m["reached_before_silence"]),
                 "" if name == PLANNER else points(m["planner_minus_this"]),
                 pct(m["reached_active"]), pct(m["left_within_28_days"]),
                 f"{100 * (1 - m['left_ever']['value']):.0f}%"]
            )  # fmt: skip
    head = ["Capacity", "Who is contacted", "Contacts", "Reached before silence",
            "Planner minus this (points)", "Reached while active", "Contacts who left in 28 days",
            "Contacts who never left"]  # fmt: skip
    return table(head, rows)


def rules_section(r: dict) -> str:
    rows = [
        [name + (" **(used)**" if name == "new students first" else ""), pct(v["planner"]),
         pct(v["random"]), pct(v["risk_all_enrolled"]), points(v["planner_minus_random"]),
         points(v["planner_minus_risk_all_enrolled"]),
         f"{v['students_contacted']:,} of {v['contacts']:,}", pct(v["left_within_28_days"]),
         f"{v['median_days_from_last_contact_to_leaving']:.0f}"]
        for name, v in r["planner"]["rules"].items()
    ]  # fmt: skip
    head = ["Rule", "Planner: reached before silence", "Random: same rule",
            "Risk, all enrolled: same rule", "Planner minus random (points)",
            "Planner minus risk, all enrolled (points)", "Different students, of all contacts",
            "Contacts who left in 28 days", "Median days from last contact to leaving"]  # fmt: skip
    return table(head, rows)


def fairness_section(r: dict) -> str:
    rows = [
        [column.replace("_", " "), g, v["leavers"], pct(v["recall"]),
         num(v["observed_per_predicted"], 2), pct(v["reached_before_silence"])]
        for column, block in r["fairness"].items()
        for g, v in block["groups"].items()
    ]  # fmt: skip
    head = ["Attribute", "Group", "Leavers", "Recall, top 10%", "Observed / predicted leavers",
            "Reached before silence"]  # fmt: skip
    gaps = [
        [c.replace("_", " "), " and ".join(b["largest_recall_gap"]["between"]),
         points(b["largest_recall_gap"])]
        for c, b in r["fairness"].items()
    ]  # fmt: skip
    return (
        table(head, rows)
        + "\n"
        + table(["Attribute", "Lowest and highest", "Recall gap (points)"], gaps)
    )


def speed_section() -> str:
    out = []
    path = RESULTS / "feature_speed.json"
    if path.exists():
        s = json.loads(path.read_text(encoding="utf-8"))
        slow, fast = s["before_v1_loops"], s["after_column_operations"]
        weeks = s["full_pipeline_features_27_weeks"]
        out.append(
            f"Building the first version's four features for all {s['enrolments']:,} enrolments "
            f"({s['rows']:,} student-weeks), with identical output. Median of {slow['runs']} runs "
            f"before and {fast['runs']} after. Commit `{s['commit']}`, {s['date']}.\n\n"
            + table(
                ["Version", "Median", "All runs (s)"],
                [
                    [
                        "Per-student loops (first version)",
                        f"{slow['median_s']:.1f} s",
                        slow["all_s"],
                    ],
                    ["Column operations", f"{fast['median_s']:.3f} s", fast["all_s"]],
                ],
            )
            + f"\nAll current features for all 27 decision weeks take {weeks['median_s']:.1f} s "
            f"(median of {weeks['runs']}).\n"
        )
    path = RESULTS / "api_speed.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        a = saved["after"]
        names = {
            "before": "Before: a thread per request, 20 polars threads",
            "after": "After: one request at a time, one polars thread",
        }

        def middle(runs: list[dict], key: str) -> str:
            values = [r[key] for r in runs]
            return f"{median(values):.0f} ({min(values):.0f} to {max(values):.0f})"

        out.append(
            f"\n`POST /plan` with {a['students_per_request']} students per request, {a['clients']} "
            f"clients and one server process on one machine, {a['requests']} requests per run. "
            f"Median of {len(a['runs'])} runs, with the lowest and highest run in brackets.\n\n"
            + table(
                ["Version", "Commit", "Median ms", "95th percentile ms", "Requests per second",
                 "Errors"],
                [
                    [names[k], f"`{v['commit']}`, {v['date']}",
                     *(middle(v["runs"], m) for m in ("p50_ms", "p95_ms", "requests_per_second")),
                     sum(r["errors"] for r in v["runs"])]
                    for k, v in saved.items()
                ],
            )
        )  # fmt: skip
    return "".join(out) or "Not measured yet.\n"


def sequence_section() -> str:
    names = {
        "auc": "ROC-AUC",
        "auprc": "Average precision",
        "recall": "Recall, top 10%",
        "precision": "Precision, top 10%",
        "reached_before_silence": "Reached before silence",
    }
    rows, about = [], {}
    for run in ("dev-2013J", "dev-2014B", "final-2014J"):
        path = RESULTS / f"sequence-{run}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        about = r["provenance"]
        for model, m in r["models"].items():
            for key, name in names.items():
                v = m[key]
                show, gap = (num, num) if key in ("auc", "auprc") else (pct, points)
                spread = ""
                if v["seed_sd"] is not None:
                    low, high = min(v["seeds"]), max(v["seeds"])
                    spread = (
                        f"{v['seed_sd']:.3f} ({low:.3f} to {high:.3f})"
                        if show is num
                        else f"{100 * v['seed_sd']:.1f} ({100 * low:.1f} to {100 * high:.1f})"
                    )
                rows.append([r["split"]["test"], name, model, show(v),
                             "" if model == SHIPPED else gap(v["minus_shipped"]),
                             spread])  # fmt: skip
    if not rows:
        return "Not measured yet.\n"
    rows.sort(
        key=lambda x: (["2013J", "2014B", "2014J"].index(x[0]), list(names.values()).index(x[1]))
    )
    return (
        f"Sequence model: average of {len(v['seeds'])} seeds, run on {about['device']} with "
        f"PyTorch {about['torch']} on {about['date']} at commit `{about['commit']}`. "
        "Intervals resample students. The spread is between seeds: standard deviation, "
        "then lowest to highest. "
        "Contacts use the planner's rules at 2% capacity.\n\n"
        + table(["Run", "Measure", "Model", "Result", "Difference to shipped", "Seed spread"], rows)
    )


def run_section(r: dict) -> str:
    s, p, q = r["split"], r["provenance"], r["silence"]
    first = r["planner"]["first_contact_days_before_leaving"]
    cal = [
        [n, num(c["ece"], 4), num(c["observed_per_predicted"], 2)]
        for n, c in r["calibration"].items()
    ]
    leak = [
        [
            LEAKAGE_LABELS[k],
            f"{v['test_students']:,}",
            num(v["auc"]),
            pct(v["precision_top_10"]),
            f"{v['already_left_top_10']:.0%}",
        ]
        for k, v in r["leakage"].items()
    ]
    stress = [
        [k, f"{v['contacts_made']:,}", num(v["auprc"]),
         pct(v["reached_before_silence"]) if "reached_before_silence" in v else "nobody contacted"]
        for k, v in r["stress"].items()
    ]  # fmt: skip
    back = q["back_within_14_days"]
    return f"""Trained on {", ".join(s["train"])} ({s["training_student_weeks"]:,} student-weeks).
Tested on {s["test"]}: {s["test_students"]:,} students, {s["test_enrolments"]:,} enrolments,
{s["test_student_weeks"]:,} student-weeks, {r["planner"]["leavers"]:,} leavers.
Run on {p["date"]} at commit `{p["commit"]}`, Python {p["python"]}, {p["machine"]}.

### Ranking students each week

Target: leaves within 28 days. The top 10% of enrolled students are flagged each week.

{weekly_section(r)}
### Contact planner

{planner_section(r)}
#### Rules for repeat contacts

Capacity {CAPACITY:.0%}. Every column in a row follows the same rule for repeats.

{rules_section(r)}
A student contacted once, early, may need a second contact later. This data cannot show what a
second contact is worth. The measure only counts who was reached at all.

For leavers the planner reached before silence, the first such contact came a median of
{first["median"]:.0f} days before leaving (middle half: {first["lower_quartile"]:.0f} to
{first["upper_quartile"]:.0f}). This is not a sign of skill: random contacts also land early.

### Common evaluation mistakes

Question: on day 56, who will withdraw? Keeping students who already left makes the answer obvious
for them, which is why that version looks almost perfect.

{
        table(
            [
                "Mistake",
                "Test students",
                "AUC",
                "Precision, top 10%",
                "Of the top 10%, already gone by day 56",
            ],
            leak,
        )
    }
### Calibration

{table(["Score", "Calibration error", "Observed / predicted leavers"], cal)}
### Stress tests

Capacity {CAPACITY:.0%}.

{table(["Case", "Contacts", "Average precision", "Reached before silence"], stress)}
### Silence

- {q["leavers_silent_14_days_or_more"]:.0%} of leavers had been silent for at least 14 days when
  they left, and {q["leavers_silent_28_days_or_more"]:.0%} for at least 28.
- {back["silent for 7 days"]:.0%} of students silent for 7 days were active again within two
  weeks. With the class-adjusted limit used for the re-engage list, {
        back["silent beyond the class norm"]:.0%} were.

### Groups

Groups with fewer than 50 leavers are shown but left out of the gaps.

{fairness_section(r)}"""


def write_report() -> None:
    final, *dev = (
        json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("final-2014J", "dev-2013J", "dev-2014B")
    )
    charts(final)
    text = f"""# Results

Generated by `early-warning report` from `results/*.json`. Do not edit by hand.

Brackets are 95% intervals from {final["provenance"]["resamples"]} resamples of whole students
(200 for measures pooled over all weeks and for calibration). In the planner tables the contact
decisions stay fixed while students are resampled. Resampling repeats some students, which nudges
average precision upwards, so its intervals sit slightly high.

**2014J is not an untouched test set.** An early exploration had already looked at it. Every design
choice in this repository was made on 2013J and 2014B, and 2014J was scored after the design was
fixed.

## Held-out run: 2014J

{run_section(final)}
## Sequence model comparison

A small recurrent network (GRU) reads each student's days one by one, up to the day before the
decision. Settings were chosen on 2013J and 2014B only.

{sequence_section()}
## What did not help

- **Boosted trees** were worse than logistic regression on 2013J and level on 2014B, so logistic
  regression was chosen. On 2014J boosted trees ranked slightly better and reached
  more leavers in time. The choice was not changed
  after seeing that.
- **Classmate comparisons as inputs** made no difference on the development runs and a small
  improvement on 2014J. They are used in the explanations and the re-engage list.
- **Moving the 7-day contact limit during breaks** did not reach more leavers on either
  development run.
- **Contacting only active students did not hold up on 2014J.** The planner's gain over
  ranking every enrolled student, at {CAPACITY:.0%} capacity, was {
        points(
            dev[0]["planner"]["capacity"][str(CAPACITY)]["risk, all enrolled"]["planner_minus_this"]
        )
    } points on 2013J, {
        points(
            dev[1]["planner"]["capacity"][str(CAPACITY)]["risk, all enrolled"]["planner_minus_this"]
        )
    } on 2014B, and {
        points(
            final["planner"]["capacity"][str(CAPACITY)]["risk, all enrolled"]["planner_minus_this"]
        )
    } on 2014J.

## Speed

{speed_section()}
## Development run: 2013J

{run_section(dev[0])}
## Development run: 2014B

{run_section(dev[1])}"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "RESULTS.md").write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
