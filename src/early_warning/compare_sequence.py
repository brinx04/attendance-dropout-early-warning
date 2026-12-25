"""Score the sequence model next to the simple ones, with the same rows, rule and measures."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from early_warning import evaluate as ev
from early_warning.data import Tables, load
from early_warning.features import BASIC, RELATIVE, WEEKS, add_outcomes, panel
from early_warning.metrics import interval, weekly_ranking
from early_warning.models import Boosted, Logistic
from early_warning.planner import is_reachable, replay, summarise
from early_warning.sequence import Sequence
from early_warning.splits import Split, held_out_rows, training_rows

SEEDS = (10, 11, 12, 13, 14)  # seeds 0 to 2 were used to choose the settings
SEQUENCE = "sequence model (GRU)"
BOOSTED = "boosted trees (+ classmates)"
MEASURES = ("auc", "auprc", "recall", "precision", "reached_before_silence")


def measures(rows: pl.DataFrame, score: np.ndarray) -> dict[str, np.ndarray]:
    ranking = weekly_ranking(rows, {"m": score}, list(WEEKS), draws=200)["m"]
    contacts = replay(rows, score, ev.CAPACITY, is_reachable(rows))
    return ranking | summarise([contacts], rows, 200)


def compare(t: Tables, split: Split, seeds: tuple[int, ...] = SEEDS, **settings) -> dict:
    keep = [*split.train, split.test]
    t = replace(t, enrolments=t.enrolments.filter(pl.col("run").is_in(keep)))
    rows = add_outcomes(panel(t), t)
    train, test = training_rows(rows, split), held_out_rows(rows, split)
    runs = {
        ev.SHIPPED: [measures(test, Logistic(BASIC).fit(train).predict(test))],
        BOOSTED: [measures(test, Boosted(BASIC + RELATIVE).fit(train).predict(test))],
        SEQUENCE: [
            measures(test, Sequence(t, seed, **settings).fit(train).predict(test)) for seed in seeds
        ],
    }
    out = {}
    for name, many in runs.items():
        out[name] = {}
        for m in MEASURES:
            # Average the seeds inside each resample, so the interval covers students. The
            # spread between seeds is given separately.
            mean = np.mean([r[m] for r in many], axis=0)
            by_seed = [float(r[m][0]) for r in many]
            out[name][m] = interval(mean) | {
                "minus_shipped": interval(mean - runs[ev.SHIPPED][0][m]),
                "seeds": by_seed,
                "seed_sd": float(np.std(by_seed, ddof=1)) if len(many) > 1 else None,
            }
    return {"split": {"name": split.name, "train": split.train, "test": split.test}, "models": out}


def write_comparison(split: Split) -> Path:
    import torch

    about = ev.provenance() | {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "resamples": 200,
    }
    result = {"provenance": about, **compare(load(), split)}
    path = ev.RESULTS / f"sequence-{split.name}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path
