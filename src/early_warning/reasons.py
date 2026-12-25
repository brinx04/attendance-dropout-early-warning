"""Plain-words signals for one contact. They describe what was seen, not why it happened."""

from __future__ import annotations

import polars as pl

from early_warning.models import Logistic

MAX_REASONS = 3

# Inputs that describe the same thing are added together before ranking.
SIGNALS = {
    "silence": ["days_silent", "never_active"],
    "activity": ["active_days_7", "active_days_28", "active_share", "clicks_7", "clicks_28"],
    "latest work": ["missed_latest"],
    "missed work": ["missed", "due"],
    "late work": ["late_share"],
    "marks": ["mean_score", "has_score"],
}


def days(n: float) -> str:
    return f"{n:.0f} day" + ("" if round(n) == 1 else "s")


def sentence(signal: str, r: dict) -> str | None:
    """Describe a signal, or return None if the student is no worse off than classmates."""
    if signal == "silence":
        if r["never_active"]:
            return "No online activity recorded yet"
        if r["days_silent"] >= r["class_days_silent"] + 2:
            return f"{days(r['days_silent'])} without activity (classmates: " + (
                f"{r['class_days_silent']:.0f})"
            )
    elif signal == "activity":
        if r["active_days_28"] <= 0.75 * r["class_active_days_28"]:
            return (
                f"Active on {days(r['active_days_28'])} in the last four weeks "
                f"(classmates: {r['class_active_days_28']:.0f})"
            )
    elif signal == "latest work":
        if r["missed_latest"] and r["class_missed_latest"] < 0.5:
            handed_in = 100 * (1 - r["class_missed_latest"])
            return f"Latest assessment not handed in ({handed_in:.0f}% of classmates did)"
    elif signal == "missed work":
        # With one assessment due, "latest work" already says this.
        if r["missed"] and r["due"] > 1:
            return f"{r['missed']} of {r['due']} assessments not handed in"
    elif signal == "late work":
        if r["late_share"] > 0:
            return f"{100 * r['late_share']:.0f}% of assessments handed in late"
    elif signal == "marks":
        if r["has_score"] and r["mean_score"] <= r["class_mean_score"] - 5:
            return f"Average mark {r['mean_score']:.0f} (classmates: {r['class_mean_score']:.0f})"
    return None


def explain(model: Logistic, rows: pl.DataFrame) -> list[list[str]]:
    """Up to three signals per row, strongest push on the score first."""
    parts = model.contributions(rows)
    at = {f: i for i, f in enumerate(model.features)}
    push = {s: parts[:, [at[c] for c in columns]].sum(axis=1) for s, columns in SIGNALS.items()}
    out = []
    for i, row in enumerate(rows.iter_rows(named=True)):
        ranked = sorted((s for s in push if push[s][i] > 0), key=lambda s: -push[s][i])
        found = [text for s in ranked if (text := sentence(s, row))]
        out.append(found[:MAX_REASONS] or ["No single signal stands out"])
    return out
