import numpy as np
import pandas as pd


def compute_attendance_rate(df):
    attendance = (
        df.groupby("student_id")[["attended_classes", "total_classes"]]
        .sum()
    )
    return attendance["attended_classes"] / attendance["total_classes"]


def compute_submission_rate(df):
    return df.groupby("student_id")["assignment_submitted"].mean()


def compute_score_trend(df):
    def slope(x):
        if len(x) < 2:
            return 0.0
        return np.polyfit(x["week"], x["test_score"], 1)[0]

    return df.groupby("student_id")[["week", "test_score"]].apply(slope)


def compute_max_consecutive_absences(df, threshold=0.65):
    result = {}

    df = df.copy()
    df["weekly_attendance_rate"] = df["attended_classes"] / df["total_classes"]

    for sid, group in df.groupby("student_id"):
        group = group.sort_values("week")
        low_attendance = (group["weekly_attendance_rate"] < threshold).astype(int)

        max_streak = 0
        current = 0

        for val in low_attendance:
            if val == 1:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0

        result[sid] = max_streak

    return result


def build_feature_table(df):
    attendance = compute_attendance_rate(df)
    submission = compute_submission_rate(df)
    trend = compute_score_trend(df)
    absences = compute_max_consecutive_absences(df)

    feature_df = (
        df[["student_id"]]
        .drop_duplicates()
        .set_index("student_id")
    )

    feature_df["attendance_rate"] = attendance
    feature_df["submission_rate"] = submission
    feature_df["test_score_trend"] = trend
    feature_df["max_consecutive_absences"] = feature_df.index.map(absences)

    return feature_df.reset_index()
