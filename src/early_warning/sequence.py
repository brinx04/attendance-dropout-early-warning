"""A small recurrent network on daily activity, compared with the simple models.

Optional: it needs PyTorch (`uv sync --group deep`). Nothing else in the project uses it.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from early_warning.data import Tables
from early_warning.features import COURSE, FIRST_ACTIVITY_DAY, MARK_DELAY, WEEKS
from early_warning.models import CourseAverage

LAST_DAY = 7 * (WEEKS.stop - 1)  # the last decision day; its own events are never needed
DAYS = LAST_DAY - FIRST_ACTIVITY_DAY
CHANNELS = [
    "active",
    "clicks",
    "class_active",
    "handed_in",
    "handed_in_late",
    "missed",
    "mark_returned",
    "mark",
    "term_progress",
]
STATIC = ["registered_early", "previous_attempts", "credits"]


def daily_inputs(t: Tables, eids: np.ndarray) -> np.ndarray:
    """Array (enrolments, days, channels). Column d holds what was known at the end of day d.

    Decision day T may only read columns before T. The network runs forward in time, so its
    state after day T - 1 cannot depend on anything later.
    """
    at = pl.DataFrame(
        {"eid": eids, "row": np.arange(len(eids))}, schema_overrides={"eid": pl.Int32}
    )
    x = np.zeros((len(eids), DAYS, len(CHANNELS)), dtype=np.float32)
    channel = {c: i for i, c in enumerate(CHANNELS)}

    def put(events: pl.DataFrame, day: str, name: str, value: str | None = None) -> None:
        e = events.join(at, on="eid").with_columns(d=pl.col(day) - FIRST_ACTIVITY_DAY)
        e = e.filter(pl.col("d").is_between(0, DAYS - 1))
        v = 1.0 if value is None else e[value].to_numpy()
        np.add.at(x[:, :, channel[name]], (e["row"].to_numpy(), e["d"].to_numpy()), v)

    put(t.activity, "day", "active")
    put(t.activity.with_columns(v=pl.col("clicks").log1p() / 5), "day", "clicks", "v")

    work = t.submissions.join(t.assessments.select("id_assessment", "due"), on="id_assessment")
    put(work, "submitted", "handed_in")
    put(work.filter(pl.col("submitted") > pl.col("due")), "submitted", "handed_in_late")
    # An assessment is missed at the end of its due day if nothing had come in by then.
    owed = t.enrolments.select("eid", *COURSE).join(
        t.assessments.filter(pl.col("due").is_not_null()), on=COURSE
    )
    on_time = work.filter(pl.col("submitted") <= pl.col("due")).select("eid", "id_assessment")
    put(owed.join(on_time, on=["eid", "id_assessment"], how="anti"), "due", "missed")
    # A mark is known from MARK_DELAY days after hand-in; carried-over marks at once.
    marks = work.filter(pl.col("score").is_not_null()).with_columns(
        back=pl.when("banked").then("submitted").otherwise(pl.col("submitted") + MARK_DELAY),
        v=(pl.col("score") - 75) / 25,
    )
    put(marks, "back", "mark_returned")
    put(marks, "back", "mark", "v")

    people = pl.DataFrame({"eid": eids}, schema_overrides={"eid": pl.Int32})
    people = people.join(t.enrolments, on="eid", how="left", maintain_order="left").join(
        t.exits, on="eid", how="left", maintain_order="left"
    )
    day = np.arange(DAYS) + FIRST_ACTIVITY_DAY
    registered = people["registered"].fill_null(-999).to_numpy()[:, None]
    left = people["left"].fill_null(999).to_numpy()[:, None]
    enrolled = (registered <= day) & (left >= day)  # leaving on day d is not known until later
    course = people.select(pl.struct(COURSE).rank("dense") - 1).to_series().to_numpy()
    for c in np.unique(course):
        m = course == c
        active = (x[m, :, channel["active"]] * enrolled[m]).sum(axis=0)
        x[m, :, channel["class_active"]] = active / np.maximum(enrolled[m].sum(axis=0), 1)
    x[:, :, channel["term_progress"]] = day / LAST_DAY
    return x


def static_inputs(rows: pl.DataFrame, average: CourseAverage) -> np.ndarray:
    """What is fixed at registration, plus the course's past leaving rate for that week."""
    rate = average.predict(rows)
    fixed = rows.select(pl.col(STATIC).cast(pl.Float64)).to_numpy() / [100.0, 1.0, 100.0]
    return np.column_stack([fixed, np.log(rate / (1 - rate)) + 3.5]).astype(np.float32)


def build_network(hidden: int, dropout: float):
    from torch import nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(len(CHANNELS), hidden, batch_first=True)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden + len(STATIC) + 1, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, daily, student, step, static):
            """Score each (student, decision day): `step` is the last column it may read."""
            import torch

            states, _ = self.gru(daily)
            return self.head(torch.cat([states[student, step], static], dim=1)).squeeze(1)

    return Network()


class Sequence:
    """GRU over the days before each decision day. Same rows and target as the other models."""

    def __init__(
        self,
        t: Tables,
        seed: int,
        hidden: int = 64,
        epochs: int = 20,
        dropout: float = 0.2,
        rate: float = 3e-3,
        batch: int = 32,
    ) -> None:
        self.t, self.seed, self.hidden, self.epochs = t, seed, hidden, epochs
        self.dropout, self.rate, self.batch = dropout, rate, batch

    def _batches(self, rows: pl.DataFrame, size: int, shuffle: np.random.Generator | None):
        """Group rows by enrolment, so each student's days are read once per pass."""
        import torch

        eids, code = np.unique(rows["eid"].to_numpy(), return_inverse=True)
        daily = torch.from_numpy(daily_inputs(self.t, eids))
        static = torch.from_numpy(static_inputs(rows, self.average))
        # Day T reads up to the column for day T - 1.
        step = torch.from_numpy(rows["day"].to_numpy().astype(np.int64) - 1 - FIRST_ACTIVITY_DAY)
        by_student = np.argsort(code, kind="stable")
        starts = np.append(np.searchsorted(code[by_student], np.arange(len(eids))), len(code))

        def batches():
            order = np.arange(len(eids)) if shuffle is None else shuffle.permutation(len(eids))
            for i in range(0, len(eids), size):
                who = order[i : i + size]
                at = np.concatenate([by_student[starts[j] : starts[j + 1]] for j in who])
                local = np.repeat(np.arange(len(who)), starts[who + 1] - starts[who])
                yield at, daily[who], torch.from_numpy(local), step[at], static[at]

        return batches

    def fit(self, rows: pl.DataFrame) -> Sequence:
        import torch

        torch.manual_seed(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.average = CourseAverage().fit(rows)
        batches = self._batches(rows, self.batch, np.random.default_rng(self.seed))
        y = torch.from_numpy(rows["leaves_soon"].to_numpy().astype(np.float32))
        self.network = build_network(self.hidden, self.dropout).to(self.device)
        steps = self.epochs * -(-rows["eid"].n_unique() // self.batch)
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=self.rate, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, self.rate, total_steps=steps)
        loss = torch.nn.BCEWithLogitsLoss()
        self.network.train()
        for _ in range(self.epochs):
            for at, *inputs in batches():
                optimiser.zero_grad()
                out = self.network(*(v.to(self.device) for v in inputs))
                loss(out, y[at].to(self.device)).backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimiser.step()
                schedule.step()
        return self

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        import torch

        out = np.zeros(rows.height)
        self.network.eval()
        with torch.no_grad():
            for at, *inputs in self._batches(rows, 512, None)():
                logits = self.network(*(v.to(self.device) for v in inputs))
                out[at] = torch.sigmoid(logits).double().cpu().numpy()
        return out
