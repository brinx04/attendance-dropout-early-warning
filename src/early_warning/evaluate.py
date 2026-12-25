"""Everything measured on one held-out run, written to results/<split>.json."""

from __future__ import annotations

import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from early_warning.data import Tables, load
from early_warning.features import BASIC, GROUPS, WEEKS, add_outcomes, features_as_of, panel
from early_warning.metrics import calibration, interval, student_weights, weekly_ranking
from early_warning.models import SEED, Logistic, fit_all, score_all
from early_warning.planner import REENGAGE, RULES, is_reachable, leavers, replay, status, summarise
from early_warning.splits import STARTS, Split, held_out_rows, training_rows

RESULTS = Path("results")
SHIPPED = "logistic (own signals)"
REPORT_WEEKS = (2, 4, 6, 8)
CAPACITIES = (0.01, 0.02, 0.05, 0.10)
CAPACITY = 0.02
RANDOM_REPEATS = 20
LEAKAGE_DAY = 56
DRAWS = 500
MIN_GROUP_LEAVERS = 50  # smaller groups are shown but left out of the largest gap


def tidy(metrics: dict[str, np.ndarray]) -> dict:
    return {k: interval(v) for k, v in metrics.items()}


def weekly_results(rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    """Flag the top 10% each week. Also the gap in average precision to the shipped model."""
    out = {}
    spans = {**{f"week {w}": [w] for w in REPORT_WEEKS}, "all weeks": list(WEEKS)}
    for label, weeks in spans.items():
        r = weekly_ranking(rows, scores, weeks, draws=DRAWS if len(weeks) == 1 else 200)
        here = rows.filter(pl.col("week").is_in(weeks))
        out[label] = {
            "students": here.height,
            "leavers": int(here["leaves_soon"].sum()),
            "models": {
                name: tidy(m | {"auprc_minus_shipped": m["auprc"] - r[SHIPPED]["auprc"]})
                for name, m in r.items()
            },
        }
    return out


def calibration_results(rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    w = student_weights(rows["student"].to_numpy(), 200)
    y = rows["leaves_soon"].to_numpy().astype(np.float32)
    out = {}
    for name in scores:
        if name in ("random", "days since last activity"):
            continue  # these are orderings, not probabilities
        c = calibration(y, scores[name].astype(np.float32), w)
        out[name] = {"ece": interval(c["ece"]), "observed_per_predicted": interval(c["ratio"]),
                     "table": c["table"]}  # fmt: skip
    return out


def policies(rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict[str, tuple]:
    rng = np.random.default_rng(SEED)
    shuffles = [rng.random(rows.height) for _ in range(RANDOM_REPEATS)]
    active = is_reachable(rows)
    tie = shuffles[0] * 1e-9  # whole courses share one average, so break ties at random
    return {
        "longest silent first": ([scores["days since last activity"] + tie], None),
        "risk, all enrolled": ([scores[SHIPPED]], None),
        "random, active only": (shuffles, active),
        "course average, active only": ([scores["course average"] + tie], active),
        "risk, active only (planner)": ([scores[SHIPPED]], active),
        "boosted trees, active only": ([scores["boosted trees (+ classmates)"]], active),
    }


PLANNER = "risk, active only (planner)"


def planner_results(rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    out = {"leavers": leavers(rows).height, "capacity": {}}
    for share in CAPACITIES:
        results = {
            name: summarise([replay(rows, s, share, mask) for s in many], rows, DRAWS)
            for name, (many, mask) in policies(rows, scores).items()
        }
        best = results[PLANNER]["reached_before_silence"]
        out["capacity"][str(share)] = {
            name: tidy(r | {"planner_minus_this": best - r["reached_before_silence"]})
            for name, r in results.items()
        }
    out["rules"] = rule_results(rows, scores)
    contacts = replay(rows, scores[SHIPPED], CAPACITY, is_reachable(rows))
    first = contacts.filter("reached_before_silence").group_by("eid").agg(pl.col("notice").max())
    out["first_contact_days_before_leaving"] = {
        q: float(first["notice"].quantile(v))
        for q, v in {"lower_quartile": 0.25, "median": 0.5, "upper_quartile": 0.75}.items()
    }
    return out


def rule_results(rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    """Compare rules for repeat contacts. Random contacts get the same rule each time."""
    out = {}
    named = policies(rows, scores)
    shipped = replay(rows, scores[SHIPPED], CAPACITY, is_reachable(rows))
    best = summarise([shipped], rows, DRAWS)["reached_before_silence"]
    for name, rule in RULES.items():
        block = {}
        for who in (PLANNER, "random, active only", "risk, all enrolled"):
            many, mask = named[who]
            contacts = [replay(rows, s, CAPACITY, mask, rule) for s in many]
            block[who] = summarise(contacts, rows, DRAWS)
        planner = replay(rows, scores[SHIPPED], CAPACITY, is_reachable(rows), rule)
        reached = planner.filter("reached_before_silence")
        nearest = reached.group_by("eid").agg(pl.col("notice").min())["notice"]
        ours, random, everyone = (block[k]["reached_before_silence"] for k in block)
        out[name] = {
            "planner": interval(ours),
            "random": interval(random),
            "risk_all_enrolled": interval(everyone),
            "planner_minus_random": interval(ours - random),
            "planner_minus_risk_all_enrolled": interval(ours - everyone),
            "shipped_minus_this": interval(best - ours),
            "left_within_28_days": interval(block[PLANNER]["left_within_28_days"]),
            "students_contacted": planner["eid"].n_unique(),
            "contacts": planner.height,
            "median_days_from_last_contact_to_leaving": nearest.median(),
        }
    return out


def silence_results(rows: pl.DataFrame, t: Tables) -> dict:
    """How silent were leavers before leaving, and how many silent students come back?"""
    gone = leavers(rows).join(rows.select("eid", "last_active").unique("eid"), on="eid", how="left")
    gap = (gone["left"] - gone["last_active"]).fill_null(999)
    seen = t.activity.select("eid", next_active="day").sort("next_active")
    r = (
        rows.with_columns(group=pl.Series(status(rows)), silent=~pl.Series(is_reachable(rows)))
        .sort("day")
        .join_asof(
            seen,
            left_on="day",
            right_on="next_active",
            by="eid",
            strategy="forward",
            check_sortedness=False,
        )
        .with_columns(back=((pl.col("next_active") - pl.col("day")) < 14).fill_null(False))
    )
    return {
        "leavers_silent_14_days_or_more": float((gap >= 14).mean()),
        "leavers_silent_28_days_or_more": float((gap >= 28).mean()),
        "back_within_14_days": {
            "silent for 7 days": float(r.filter("silent")["back"].mean()),
            "silent beyond the class norm": float(
                r.filter(pl.col("group") == REENGAGE)["back"].mean()
            ),
        },
        "share_of_student_weeks": dict(
            r.group_by("group").agg((pl.len() / r.height).alias("share")).sort("group").iter_rows()
        ),
        "active_by_week": [
            (w, float(a))
            for w, a in rows.group_by("week")
            .agg((pl.col("active_days_7") > 0).mean())
            .sort("week")
            .iter_rows()
        ],
    }


def leakage_results(t: Tables, split: Split) -> dict:
    """The same model with and without three common mistakes.

    Question: on day 56, who will go on to withdraw? Each mistake is added on its own, then
    all together.
    """
    lengths = 270  # no run is longer, so every outcome is known after this many days
    start = STARTS[split.test]
    finished = [r for r in split.train if (start - STARTS[r]).days >= 240]
    runs = [*finished, split.test]
    use = replace(t, enrolments=t.enrolments.filter(pl.col("run").is_in(runs)))
    nobody_left = replace(use, exits=use.exits.clear())

    def table(keep_departed: bool, whole_term: bool) -> pl.DataFrame:
        rows = features_as_of(nobody_left if keep_departed else use, LEAKAGE_DAY)
        if whole_term:
            later = features_as_of(nobody_left, lengths).drop("week")
            rows = rows.select("eid", "week").join(later, on="eid").sort("eid")
        # The model's target column is reused for "withdraws at any later point".
        rows = add_outcomes(rows, use)
        return rows.with_columns(leaves_soon=pl.col("leaves_ever"))

    def score(rows: pl.DataFrame, random_split: bool) -> dict:
        if random_split:
            held_out = np.random.default_rng(SEED).random(rows.height) < 0.25
            train, test = rows.filter(~held_out), rows.filter(held_out)
        else:
            train = rows.filter(pl.col("run").is_in(finished))
            test = rows.filter(pl.col("run") == split.test)
        p = Logistic(BASIC).fit(train).predict(test)
        ranking = weekly_ranking(test, {"m": p}, [LEAKAGE_DAY // 7], draws=DRAWS)["m"]
        w = student_weights(test["student"].to_numpy(), 200)
        y = test["leaves_soon"].to_numpy()
        flagged = test[np.argsort(-p, kind="stable")[: int(0.10 * test.height)]]
        gone = (flagged["left"] < LEAKAGE_DAY).fill_null(False)
        auc = np.array([roc_auc_score(y, p, sample_weight=row) for row in w])
        return {
            "test_students": test.height,
            "withdraw_rate": float(y.mean()),
            "auc": interval(auc),
            "precision_top_10": interval(ranking["precision"]),
            "already_left_top_10": float(gone.mean()),
        }

    honest, departed = table(False, False), table(True, False)
    return {
        "honest": score(honest, False),
        "random split": score(honest, True),
        "students who already left are kept": score(departed, False),
        "whole-term totals as inputs": score(table(False, True), False),
        "all three mistakes": score(table(True, True), True),
    }


def stress_results(t: Tables, rows: pl.DataFrame, split: Split, scores: dict) -> dict:
    """Late activity data, and courses the model has never seen."""
    train, test = training_rows(rows, split), held_out_rows(rows, split)
    base = scores[SHIPPED]
    late = add_outcomes(panel(t, activity_delay=7), t).filter(
        pl.col("run").is_in([*split.train, split.test])
    )
    late_test = held_out_rows(late, split)
    assert late_test["eid"].equals(test["eid"]) and late_test["week"].equals(test["week"])
    unaware = Logistic(BASIC).fit(train).predict(late_test)
    aware = Logistic(BASIC).fit(training_rows(late, split)).predict(late_test)

    unseen = np.zeros(test.height)
    for m in test["module"].unique().sort():
        here = (test["module"] == m).to_numpy()
        model = Logistic(BASIC).fit(train.filter(pl.col("module") != m))
        unseen[here] = model.predict(test.filter(here))

    cases = {
        "normal": (base, is_reachable(test)),
        "activity 7 days late, not adjusted": (unaware, is_reachable(late_test)),
        "activity 7 days late, adjusted": (aware, is_reachable(late_test, feed_delay=7)),
        "course never seen before": (unseen, is_reachable(test)),
    }
    ranking = weekly_ranking(test, {k: s for k, (s, _) in cases.items()}, list(WEEKS), draws=200)
    out = {}
    for name, (s, mask) in cases.items():
        contacts = replay(test, s, CAPACITY, mask)
        planned = summarise([contacts], test, DRAWS) if contacts.height else {}
        keep = ("reached_before_silence", "reached_active", "left_within_28_days", "contacts")
        out[name] = tidy(ranking[name] | {k: planned[k] for k in keep if k in planned})
        out[name]["contacts_made"] = contacts.height
    return out


def group_labels(rows: pl.DataFrame, column: str) -> pl.Series:
    """Deprivation is reported in fifths. The source has ten bands, too few leavers in each."""
    values = rows[column]
    if column == "imd_band":
        low = values.str.split("-").list.first().cast(pl.Int32) // 20 * 20
        values = low.cast(pl.String) + "-" + (low + 20).cast(pl.String) + "%"
    return values.fill_null("not recorded")


def fairness_results(rows: pl.DataFrame, score: np.ndarray) -> dict:
    """Recall, calibration and planner reach for each group, with student resampling."""
    order = rows.select("week", score=pl.Series(score)).select(
        rank=pl.col("score").rank("ordinal", descending=True).over("week"),
        n=pl.len().over("week"),
    )
    flagged = (order["rank"] <= 0.10 * order["n"]).to_numpy()
    y = rows["leaves_soon"].to_numpy()
    w = student_weights(rows["student"].to_numpy(), DRAWS)
    contacts = replay(rows, score, CAPACITY, is_reachable(rows))
    reached = contacts.filter("reached_before_silence")["eid"].unique()
    gone = leavers(rows).join(rows.select("eid", *GROUPS).unique("eid"), on="eid")
    gone_reached = gone["eid"].is_in(reached.implode()).to_numpy()
    gone_w = student_weights(gone["student"].to_numpy(), DRAWS)

    out = {}
    for column in GROUPS:
        values, gone_values = group_labels(rows, column), group_labels(gone, column).to_numpy()
        groups, recalls = {}, {}
        for g in sorted(values.unique()):
            m = (values == g).to_numpy()
            hit, all_leavers = w[:, m & y & flagged].sum(axis=1), w[:, m & y].sum(axis=1)
            recalls[g] = hit / all_leavers
            gm = gone_values == g
            groups[g] = {
                "leavers": int(gm.sum()),
                "recall": interval(recalls[g]),
                "observed_per_predicted": interval(all_leavers / (w[:, m] @ score[m])),
                "reached_before_silence": interval(
                    gone_w[:, gm & gone_reached].sum(axis=1) / gone_w[:, gm].sum(axis=1)
                ),
            }
        known = [
            g for g in groups if g != "not recorded" and groups[g]["leavers"] >= MIN_GROUP_LEAVERS
        ]
        low, high = (f(known, key=lambda g: recalls[g][0]) for f in (min, max))
        out[column] = {
            "groups": groups,
            "largest_recall_gap": {
                "between": [low, high],
                **interval(recalls[high] - recalls[low]),
            },
        }
    return out


def provenance() -> dict:
    def git(*args: str) -> str:
        run = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return run.stdout.strip()

    return {
        "date": date.today().isoformat(),
        "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "pyproject.toml")),
        "machine": f"{platform.system()} {platform.machine()}, {platform.processor()}",
        "python": platform.python_version(),
        "resamples": DRAWS,
    }


def measure(t: Tables, split: Split) -> dict:
    """Fit on the training runs and measure everything on the test run."""
    # Runs outside this split are removed at the start, so they cannot be looked at.
    keep = [*split.train, split.test]
    t = replace(t, enrolments=t.enrolments.filter(pl.col("run").is_in(keep)))
    rows = add_outcomes(panel(t), t)
    train, test = training_rows(rows, split), held_out_rows(rows, split)
    scores = score_all(fit_all(train), test)
    sections = {
        "weekly": lambda: weekly_results(test, scores),
        "calibration": lambda: calibration_results(test, scores),
        "planner": lambda: planner_results(test, scores),
        "silence": lambda: silence_results(test, t),
        "leakage": lambda: leakage_results(t, split),
        "stress": lambda: stress_results(t, rows, split, scores),
        "fairness": lambda: fairness_results(test, scores[SHIPPED]),
    }
    # The heavy work happens inside numpy and polars, which release the interpreter lock.
    with ThreadPoolExecutor(max_workers=4) as pool:
        running = {name: pool.submit(run) for name, run in sections.items()}
        done = {name: job.result() for name, job in running.items()}
    about = {
        "name": split.name,
        "train": split.train,
        "test": split.test,
        "training_student_weeks": train.height,
        "test_student_weeks": test.height,
        "test_enrolments": test["eid"].n_unique(),
        "test_students": test["student"].n_unique(),
    }
    return {"split": about, **done}


def evaluate(split: Split) -> Path:
    before = provenance()  # recorded first, so it describes the code that ran
    result = {"provenance": before, **measure(load(), split)}
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{split.name}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path
