"""A small service: send this week's class, get back whom to contact and why."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import polars as pl
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from early_warning.features import FIRST_ACTIVITY_DAY, WEEKS, with_class_context
from early_warning.models import Logistic
from early_warning.planner import REENGAGE, WAIT, is_reachable, plan_week, status
from early_warning.reasons import explain

MAX_STUDENTS = 5000


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Student(Strict):
    id: str = Field(min_length=1, max_length=64)
    course: str = Field(min_length=1, max_length=64)
    days_without_activity: int | None = Field(
        ge=0, le=400, description="Full days since the last activity. Null if never active."
    )
    active_days_last_7: int = Field(ge=0, le=7)
    active_days_last_28: int = Field(ge=0, le=28)
    active_days_since_start: int = Field(ge=0, le=400)
    clicks_last_7: int = Field(ge=0)
    clicks_last_28: int = Field(ge=0)
    assessments_due: int = Field(ge=0, le=200)
    assessments_missed: int = Field(ge=0, le=200)
    assessments_late: int = Field(ge=0, le=200)
    missed_latest: bool = False
    average_mark: float | None = Field(default=None, ge=0, le=100)
    registered_days_before_start: int = Field(default=0, ge=-400, le=1000)
    previous_attempts: int = Field(default=0, ge=0, le=20)
    credits: int = Field(ge=0, le=1000)
    contacted_in_last_4_weeks: bool = False
    contacted_before: bool = Field(
        default=False, description="Any earlier contact this term. New students come first."
    )

    @model_validator(mode="after")
    def counts_fit_together(self) -> Student:
        if self.assessments_missed + self.assessments_late > self.assessments_due:
            raise ValueError("missed and late assessments exceed the number due")
        if self.active_days_last_7 > self.active_days_last_28:
            raise ValueError("active_days_last_7 exceeds active_days_last_28")
        active_lately = self.days_without_activity is not None and self.days_without_activity < 7
        if active_lately != (self.active_days_last_7 > 0):
            raise ValueError("days_without_activity and active_days_last_7 disagree")
        return self


class PlanRequest(Strict):
    week: int = Field(ge=WEEKS.start, le=WEEKS.stop - 1, description="Weeks since the start")
    capacity: int = Field(ge=0, le=MAX_STUDENTS, description="Contacts staff can make this week")
    students: list[Student] = Field(
        min_length=1,
        max_length=MAX_STUDENTS,
        description="Everyone enrolled. Classmates are compared, so send whole classes.",
    )

    @model_validator(mode="after")
    def ids_are_unique(self) -> PlanRequest:
        if len({s.id for s in self.students}) != len(self.students):
            raise ValueError("student ids must be unique")
        return self


class Listed(BaseModel):
    id: str
    risk: float = Field(description="Estimated chance of leaving within 28 days")
    reasons: list[str]


class Plan(BaseModel):
    contact: list[Listed]
    re_engage: list[Listed]
    wait: list[str] = Field(description="Quiet, but no more than classmates")


def to_rows(body: PlanRequest) -> pl.DataFrame:
    """Turn a request into the columns the model was trained on."""
    day = 7 * body.week
    raw = pl.DataFrame([s.model_dump() for s in body.students], infer_schema_length=None)
    due = pl.max_horizontal("assessments_due", 1)
    mark = pl.col("average_mark").cast(pl.Float64)
    return with_class_context(
        raw.select(
            "id",
            module="course",
            run=pl.lit("now"),
            week=pl.lit(body.week),
            days_silent=pl.col("days_without_activity").fill_null(day - FIRST_ACTIVITY_DAY),
            never_active=pl.col("days_without_activity").is_null().cast(pl.Int8),
            active_days_7="active_days_last_7",
            active_days_28="active_days_last_28",
            active_share=pl.col("active_days_since_start") / day,
            clicks_7=pl.col("clicks_last_7").log1p(),
            clicks_28=pl.col("clicks_last_28").log1p(),
            due="assessments_due",
            missed="assessments_missed",
            missed_share=pl.col("assessments_missed") / due,
            missed_latest=pl.col("missed_latest").cast(pl.Int8),
            late_share=pl.col("assessments_late") / due,
            mean_score=mark,
            has_score=mark.is_not_null().cast(pl.Int8),
            registered_early="registered_days_before_start",
            previous_attempts="previous_attempts",
            credits="credits",
            resting="contacted_in_last_4_weeks",
            contacted_before="contacted_before",
        )
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", "model/risk_model.json"))
    app.state.model = Logistic.from_dict(json.loads(path.read_text(encoding="utf-8")))
    yield


app = FastAPI(title="Dropout early warning", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/plan")
async def plan(body: PlanRequest, request: Request) -> Plan:
    # Async on purpose: the work is a few milliseconds of pure CPU, and running requests one
    # after another is faster than letting threads compete. See docs/RESULTS.md, Speed.
    model: Logistic = request.app.state.model
    rows = to_rows(body)
    risk = model.predict(rows)
    state = status(rows)
    contact = plan_week(
        risk,
        is_reachable(rows),
        rows["resting"].to_numpy(),
        body.capacity,
        rows["contacted_before"].to_numpy(),
    )
    silent = np.flatnonzero(state == REENGAGE)
    silent = silent[np.argsort(-risk[silent], kind="stable")]
    ids = rows["id"]

    def listed(which: np.ndarray) -> list[Listed]:
        if not len(which):
            return []
        why = explain(model, rows[which])
        return [
            Listed(id=ids[int(i)], risk=round(float(risk[i]), 4), reasons=r)
            for i, r in zip(which, why, strict=True)
        ]

    waiting = [ids[int(i)] for i in np.flatnonzero(state == WAIT)]
    return Plan(contact=listed(contact), re_engage=listed(silent), wait=waiting)
