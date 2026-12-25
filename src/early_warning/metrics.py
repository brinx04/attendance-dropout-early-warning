"""Ranking and calibration metrics, with intervals that resample whole students."""

from __future__ import annotations

import numpy as np
import polars as pl

SEED = 7


def student_weights(students: np.ndarray, draws: int, seed: int = SEED) -> np.ndarray:
    """Weights (draws + 1, rows). Row 0 is the original sample; the rest are resamples.

    A student drawn twice counts twice in every week and on every course they take.
    """
    ids, code = np.unique(students, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=draws
    )
    counts = np.vstack([np.ones(len(ids), dtype=int), counts]).astype(np.float32)
    return counts[:, code]


def ranked(y: np.ndarray, score: np.ndarray, w: np.ndarray, share: float) -> dict[str, np.ndarray]:
    """Weighted top-share hits and average precision for one week, for every draw."""
    # Ties are broken at random, so a tied rule gets no credit for the row order.
    order = np.lexsort((np.random.default_rng(SEED).random(len(y)), -score))
    w, hit = w[:, order], y[order].astype(np.float32)
    seen = np.cumsum(w, axis=1, dtype=np.float64)
    hits = np.cumsum(w * hit, axis=1, dtype=np.float64)
    total, positives = seen[:, -1], hits[:, -1]
    picked = seen <= share * total[:, None]
    precision_here = np.divide(hits, seen, out=np.zeros_like(hits), where=seen > 0)
    return {
        "flagged": (w * picked).sum(axis=1),
        "caught": (w * hit * picked).sum(axis=1),
        "positives": positives,
        "auprc": (w * hit * precision_here).sum(axis=1) / positives,
        # Share of (leaver, other) pairs in the right order.
        "auc": (w * hit * ((total - positives)[:, None] - (seen - hits))).sum(axis=1)
        / (positives * (total - positives)),
    }


def interval(draws: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return {"value": float(draws[0]), "low": float(low), "high": float(high)}


def weekly_ranking(
    rows: pl.DataFrame,
    scores: dict[str, np.ndarray],
    weeks: list[int],
    target: str = "leaves_soon",
    share: float = 0.10,
    draws: int = 500,
) -> dict[str, dict[str, np.ndarray]]:
    """Metrics for flagging the top `share` each week, pooled over `weeks`, per draw."""
    w_all = student_weights(rows["student"].to_numpy(), draws)
    week, y = rows["week"].to_numpy(), rows[target].to_numpy()
    out = {}
    for name, s in scores.items():
        parts = [ranked(y[m], s[m], w_all[:, m], share) for m in (week == k for k in weeks)]
        flagged, caught, positives = (
            sum(p[k] for p in parts) for k in ("flagged", "caught", "positives")
        )
        out[name] = {
            "precision": caught / flagged,
            "recall": caught / positives,
            "auprc": np.mean([p["auprc"] for p in parts], axis=0),
            "auc": np.mean([p["auc"] for p in parts], axis=0),
        }
    return out


def calibration(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error over equal-sized groups, plus predicted against observed."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    group = np.searchsorted(edges, p, side="right")
    error, table = np.zeros(w.shape[0]), []
    total = w.sum(axis=1)
    for g in range(bins):
        m = group == g
        if not m.any():
            continue
        n = w[:, m].sum(axis=1)
        predicted, observed = w[:, m] @ p[m] / n, w[:, m] @ y[m] / n
        error += n / total * np.abs(predicted - observed)
        table.append(
            {"predicted": float(predicted[0]), "observed": float(observed[0]), "n": int(m.sum())}
        )
    return {
        "ece": error,
        "ratio": (w @ y) / (w @ p),  # observed leavers per predicted leaver
        "table": table,
    }
