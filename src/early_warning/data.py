"""Download OULAD, check it, and turn it into the tables the pipeline uses."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
SHA256 = "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4"
ROWS = {
    "assessments": 206,
    "courses": 22,
    "studentAssessment": 173_912,
    "studentInfo": 32_593,
    "studentRegistration": 32_593,
    "studentVle": 10_655_280,
}
RAW = Path("data/raw")
KEY = ["code_module", "code_presentation", "id_student"]


@dataclass(frozen=True)
class Tables:
    """OULAD with one integer id (`eid`) per enrolment.

    `enrolments` never holds the final result or the leaving date. Those live in
    `exits`, so a feature cannot pick them up by accident.
    """

    enrolments: pl.DataFrame  # eid, student, module, run, registered, study load, group columns
    exits: pl.DataFrame  # eid, left (day the student unregistered)
    activity: pl.DataFrame  # eid, day, clicks (one row per active day)
    submissions: pl.DataFrame  # eid, id_assessment, submitted, banked, score
    assessments: pl.DataFrame  # id_assessment, module, run, due, weight


def download(raw: Path = RAW) -> None:
    """Fetch the archive from UCI, verify its checksum, and unpack it."""
    if all((raw / f"{name}.csv").exists() for name in ROWS):
        return
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "oulad.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=60) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        partial.replace(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"{archive} has SHA-256 {digest}, expected {SHA256}")
    with zipfile.ZipFile(archive) as z:
        for name in ROWS:
            z.extract(f"{name}.csv", raw)


def read_raw(raw: Path = RAW) -> dict[str, pl.DataFrame]:
    out = {}
    for name, expected in ROWS.items():
        # OULAD marks missing values with "?" in some files and blanks in others.
        df = pl.read_csv(raw / f"{name}.csv", null_values=["?", ""], infer_schema_length=100_000)
        if df.height != expected:
            raise ValueError(f"{name}.csv has {df.height} rows, expected {expected}")
        out[name] = df
    return out


def build_tables(raw: dict[str, pl.DataFrame]) -> Tables:
    people = (
        raw["studentInfo"]
        .join(raw["studentRegistration"], on=KEY, how="left", validate="1:1")
        .sort(KEY)
        # 93 students are marked Withdrawn with no leaving date. Nobody can say in which
        # week they left, so they can be neither scored nor counted.
        .filter(
            ~((pl.col("final_result") == "Withdrawn") & pl.col("date_unregistration").is_null())
        )
        .with_row_index("eid")
        .with_columns(pl.col("eid").cast(pl.Int32))
    )
    ids = people.select("eid", *KEY)
    enrolments = people.select(
        "eid",
        student="id_student",
        module="code_module",
        run="code_presentation",
        registered="date_registration",
        previous_attempts="num_of_prev_attempts",
        credits="studied_credits",
        gender="gender",
        age_band="age_band",
        disability="disability",
        # The source writes one band as "10-20" and the others as "0-10%".
        imd_band=pl.col("imd_band").str.strip_suffix("%"),
    )
    exits = people.select("eid", left="date_unregistration").drop_nulls()
    activity = (
        raw["studentVle"]
        .join(ids, on=KEY)
        .group_by("eid", day="date")
        .agg(clicks=pl.col("sum_click").sum())
        .sort("eid", "day")
    )
    assessments = raw["assessments"].select(
        "id_assessment", "weight", module="code_module", run="code_presentation", due="date"
    )
    submissions = (
        raw["studentAssessment"]
        .join(raw["assessments"].select("id_assessment", *KEY[:2]), on="id_assessment")
        .join(ids, on=KEY)
        .select(
            "eid",
            "id_assessment",
            submitted="date_submitted",
            banked=pl.col("is_banked") == 1,
            score="score",
        )
        .sort("eid", "id_assessment")
    )
    return Tables(enrolments, exits, activity, submissions, assessments)


def load(raw: Path = RAW) -> Tables:
    download(raw)
    return build_tables(read_raw(raw))
