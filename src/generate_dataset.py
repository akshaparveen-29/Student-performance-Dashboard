"""Synthetic dataset generator for Student Performance & Academic Analytics.

Generates a reproducible synthetic dataset of 500 unique students across 10
academic and lifestyle attributes, plus controlled missing values and duplicate
records in the raw CSV so the data cleaning pipeline can audit and remediate them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw_student_performance.csv"

COLUMNS = [
    "Student_ID",
    "Gender",
    "Age",
    "Study_Hours",
    "Attendance_Percentage",
    "Assignment_Score",
    "Internal_Marks",
    "Final_Marks",
    "Sleep_Hours",
    "Performance_Category",
]


def assign_performance_category(final_marks: float) -> str:
    """Map numeric Final_Marks (0-100) to an academic performance category."""
    if pd.isna(final_marks):
        return np.nan
    if final_marks >= 80.0:
        return "Excellent"
    if final_marks >= 65.0:
        return "Good"
    if final_marks >= 50.0:
        return "Average"
    return "Needs Improvement"


def generate_synthetic_students(
    n_students: int = 500,
    seed: int = 42,
    inject_quality_issues: bool = True,
) -> pd.DataFrame:
    """Create a realistic synthetic student performance dataset.

    Args:
        n_students: Number of unique students to generate (default 500).
        seed: Random seed for reproducibility.
        inject_quality_issues: When True, injects controlled missing values and
            duplicate records into the raw output so the cleaning pipeline
            demonstrates deduplication and imputation while yielding n_students
            unique records after cleaning.

    Returns:
        DataFrame with the 10 required student performance columns.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{idx:04d}" for idx in range(1, n_students + 1)]
    genders = rng.choice(["Female", "Male"], size=n_students, p=[0.51, 0.49])
    ages = rng.choice(
        [17, 18, 19, 20, 21, 22, 23, 24],
        size=n_students,
        p=[0.04, 0.16, 0.24, 0.24, 0.16, 0.09, 0.05, 0.02],
    )

    # Sleep hours centered near 6.9 hrs/night
    sleep_hours = np.clip(rng.normal(loc=6.9, scale=1.05, size=n_students), 4.0, 9.5)

    # Study hours positively influenced by healthy sleep (severe deprivation lowers focus)
    sleep_focus_adj = np.where(sleep_hours < 5.5, -0.5, 0.0)
    gender_study_offset = np.where(genders == "Female", 0.22, -0.10)
    study_hours = np.clip(
        rng.normal(loc=4.15, scale=1.65, size=n_students)
        + sleep_focus_adj
        + gender_study_offset,
        0.5,
        9.5,
    )

    # Attendance correlates moderately with study consistency
    attendance_pct = np.clip(
        72.0 + 2.15 * study_hours + rng.normal(loc=0.0, scale=9.2, size=n_students),
        42.0,
        100.0,
    )

    # Assignment score depends on study hours and attendance
    assignment_score = np.clip(
        29.0
        + 4.25 * study_hours
        + 0.24 * attendance_pct
        + rng.normal(loc=0.0, scale=7.8, size=n_students),
        18.0,
        100.0,
    )

    # Internal marks reflect assignments, attendance, and study hours
    internal_marks = np.clip(
        10.0
        + 0.42 * assignment_score
        + 0.22 * attendance_pct
        + 2.0 * study_hours
        + rng.normal(loc=0.0, scale=6.2, size=n_students),
        18.0,
        100.0,
    )

    # Final marks combine internal assessment, study effort, attendance threshold, and sleep
    attendance_penalty = np.where(attendance_pct < 75.0, -5.0, 0.0)
    sleep_penalty = np.where(
        sleep_hours < 5.5,
        -4.2,
        np.where(sleep_hours > 8.8, -1.5, 0.0),
    )
    final_marks = np.clip(
        5.5
        + 0.48 * internal_marks
        + 0.16 * assignment_score
        + 2.55 * study_hours
        + 0.14 * attendance_pct
        + attendance_penalty
        + sleep_penalty
        + rng.normal(loc=0.0, scale=5.8, size=n_students),
        15.0,
        100.0,
    )

    df = pd.DataFrame(
        {
            "Student_ID": student_ids,
            "Gender": genders,
            "Age": ages.astype(int),
            "Study_Hours": np.round(study_hours, 1),
            "Attendance_Percentage": np.round(attendance_pct, 1),
            "Assignment_Score": np.round(assignment_score, 1),
            "Internal_Marks": np.round(internal_marks, 1),
            "Final_Marks": np.round(final_marks, 1),
            "Sleep_Hours": np.round(sleep_hours, 1),
        }
    )
    df["Performance_Category"] = df["Final_Marks"].apply(assign_performance_category)

    if inject_quality_issues:
        df = _inject_raw_quality_issues(df, rng)

    return df[COLUMNS]


def _inject_raw_quality_issues(
    df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Introduce controlled missing values and duplicates for preprocessing demo."""
    raw = df.copy()

    # Inject 20 missing values across numeric academic/lifestyle columns
    nullable_cols = [
        "Study_Hours",
        "Attendance_Percentage",
        "Assignment_Score",
        "Internal_Marks",
        "Sleep_Hours",
    ]
    used_pairs: set[tuple[int, str]] = set()
    while len(used_pairs) < 20:
        row_idx = int(rng.integers(0, len(raw)))
        col_name = str(rng.choice(nullable_cols))
        if (row_idx, col_name) not in used_pairs:
            used_pairs.add((row_idx, col_name))
            raw.loc[row_idx, col_name] = np.nan

    # Append 10 duplicate records (8 exact duplicates + 2 duplicate Student_ID rows)
    dup_indices = rng.choice(len(raw), size=10, replace=False)
    duplicates = raw.iloc[dup_indices].copy()
    raw = pd.concat([raw, duplicates], ignore_index=True)

    # Shuffle order slightly while keeping deterministic seed
    raw = raw.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return raw


def save_dataset(df: pd.DataFrame, output_path: Path = DEFAULT_RAW_PATH) -> Path:
    """Save generated dataset to CSV, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic student performance dataset."
    )
    parser.add_argument(
        "--students",
        type=int,
        default=500,
        help="Number of unique students to generate (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Output CSV file path.",
    )
    args = parser.parse_args()

    df = generate_synthetic_students(
        n_students=args.students,
        seed=args.seed,
        inject_quality_issues=True,
    )
    saved_path = save_dataset(df, args.output)
    print(f"Generated raw synthetic dataset: {saved_path}")
    print(f"Rows: {len(df)} | Missing cells: {int(df.isna().sum().sum())} | Exact duplicates: {int(df.duplicated().sum())}")


if __name__ == "__main__":
    main()
