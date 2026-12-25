"""Baselines and models. Each returns one score per row; higher means contact sooner."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from early_warning.features import BASIC, RELATIVE

SEED = 20
BLOCK = 4  # weeks per cell in the course average
PRIOR = 200  # how many rows of the overall average each cell is blended with


@dataclass
class CourseAverage:
    """Past 28-day leaving rate for this course at this point of the term."""

    cells: dict[tuple[str, int], float] = field(default_factory=dict)
    blocks: dict[int, float] = field(default_factory=dict)
    overall: float = 0.0

    def fit(self, rows: pl.DataFrame) -> CourseAverage:
        r = rows.with_columns(block=pl.col("week") // BLOCK)
        self.overall = r["leaves_soon"].mean()
        self.blocks = dict(r.group_by("block").agg(pl.col("leaves_soon").mean()).iter_rows())
        cells = r.group_by("module", "block").agg(pl.col("leaves_soon").sum(), n=pl.len())
        self.cells = {
            (m, b): (hits + PRIOR * self.blocks[b]) / (n + PRIOR)
            for m, b, hits, n in cells.iter_rows()
        }
        return self

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        """Unseen courses use the average over all courses at that point of the term."""
        pairs = rows.select("module", pl.col("week") // BLOCK).iter_rows()
        return np.array(
            [self.cells.get((m, b), self.blocks.get(b, self.overall)) for m, b in pairs]
        )


def matrix(rows: pl.DataFrame, features: list[str], average: CourseAverage) -> np.ndarray:
    rate = average.predict(rows)
    x = rows.select(pl.col(features).cast(pl.Float64)).to_numpy()
    return np.column_stack([x, np.log(rate / (1 - rate))])


@dataclass
class Logistic:
    """Logistic regression with its scaling, kept as plain numbers so it saves to JSON."""

    features: list[str]
    average: CourseAverage | None = None
    fill: np.ndarray | None = None
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    intercept: float = 0.0

    def fit(self, rows: pl.DataFrame) -> Logistic:
        from sklearn.linear_model import LogisticRegression  # only needed for training

        self.average = CourseAverage().fit(rows)
        x = matrix(rows, self.features, self.average)
        self.fill = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), self.fill, x)
        self.mean, self.scale = x.mean(axis=0), x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        model = LogisticRegression(max_iter=1000)
        model.fit((x - self.mean) / self.scale, rows["leaves_soon"].to_numpy())
        self.coef, self.intercept = model.coef_[0], float(model.intercept_[0])
        return self

    def contributions(self, rows: pl.DataFrame) -> np.ndarray:
        """How far each input moves the log-odds away from an average student."""
        x = matrix(rows, self.features, self.average)
        x = np.where(np.isnan(x), self.fill, x)
        return (x - self.mean) / self.scale * self.coef

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.contributions(rows).sum(axis=1) + self.intercept)))

    def to_dict(self) -> dict:
        return {
            "features": self.features,
            "fill": self.fill.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "course_average": {
                "cells": [[m, b, rate] for (m, b), rate in sorted(self.average.cells.items())],
                "blocks": sorted(self.average.blocks.items()),
                "overall": self.average.overall,
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> Logistic:
        a = d["course_average"]
        average = CourseAverage(
            {(m, b): rate for m, b, rate in a["cells"]}, dict(a["blocks"]), a["overall"]
        )
        arrays = {k: np.array(d[k], dtype=float) for k in ("fill", "mean", "scale", "coef")}
        return cls(d["features"], average, intercept=d["intercept"], **arrays)


@dataclass
class Boosted:
    features: list[str]
    average: CourseAverage | None = None
    model: object = None

    def fit(self, rows: pl.DataFrame) -> Boosted:
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.average = CourseAverage().fit(rows)
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=200,
            early_stopping=False, random_state=SEED,
        )  # fmt: skip
        self.model.fit(matrix(rows, self.features, self.average), rows["leaves_soon"].to_numpy())
        return self

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        return self.model.predict_proba(matrix(rows, self.features, self.average))[:, 1]


def fit_all(train: pl.DataFrame) -> dict[str, object]:
    return {
        "course average": CourseAverage().fit(train),
        "logistic (own signals)": Logistic(BASIC).fit(train),
        "logistic (+ classmates)": Logistic(BASIC + RELATIVE).fit(train),
        "boosted trees (+ classmates)": Boosted(BASIC + RELATIVE).fit(train),
    }


def score_all(models: dict[str, object], rows: pl.DataFrame) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return {
        "random": rng.random(rows.height),
        "days since last activity": rows["days_silent"].to_numpy().astype(float),
        **{name: m.predict(rows) for name, m in models.items()},
    }
