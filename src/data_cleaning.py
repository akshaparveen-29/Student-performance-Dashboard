"""Data cleaning and preprocessing pipeline for Student Performance dataset.

Performs:
1. Raw dataset audit (row count, missing values, duplicates)
2. Duplicate removal (exact rows and duplicate Student_ID records)
3. Missing value imputation (median imputation for numeric features)
4. Range validation, type enforcement, and category consistency check
5. Export of cleaned CSV and structured JSON audit report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.generate_dataset import COLUMNS, assign_performance_category

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw_student_performance.csv"
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "data" / "cleaned_student_performance.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "cleaning_report.json"

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Age": (15, 35),
    "Study_Hours": (0.0, 16.0),
    "Attendance_Percentage": (0.0, 100.0),
    "Assignment_Score": (0.0, 100.0),
    "Internal_Marks": (0.0, 100.0),
    "Final_Marks": (0.0, 100.0),
    "Sleep_Hours": (0.0, 16.0),
}


def clean_student_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and preprocess the raw student performance DataFrame.

    Args:
        df_raw: Raw DataFrame loaded from CSV.

    Returns:
        Tuple of (cleaned DataFrame, structured cleaning audit dictionary).
    """
    df = df_raw.copy()

    # Standardize string columns first so duplicate detection is accurate
    for col in ["Student_ID", "Gender", "Performance_Category"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    raw_rows = int(len(df))
    missing_before = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing_before = int(sum(missing_before.values()))
    exact_dups_before = int(df.duplicated().sum())
    id_dups_before = int(df.duplicated(subset=["Student_ID"]).sum())

    # 1. Remove duplicate records (exact duplicates first, then Student_ID duplicates)
    df = df.drop_duplicates(keep="first")
    df = df.drop_duplicates(subset=["Student_ID"], keep="first").reset_index(drop=True)
    rows_after_dedup = int(len(df))

    # 2. Enforce numeric types and impute missing numeric values with column medians
    imputation_values: dict[str, float] = {}
    for col, (low, high) in NUMERIC_BOUNDS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        missing_count = int(df[col].isna().sum())
        median_val = round(float(df[col].median()), 1)
        if missing_count > 0:
            df[col] = df[col].fillna(median_val)
        imputation_values[col] = median_val
        df[col] = df[col].clip(lower=low, upper=high)

        if col == "Age":
            df[col] = df[col].round(0).astype(int)
        else:
            df[col] = df[col].round(1)

    # 3. Handle missing categorical fields if any and ensure Performance_Category matches Final_Marks
    if df["Gender"].isna().any():
        mode_gender = str(df["Gender"].mode().iloc[0])
        df["Gender"] = df["Gender"].fillna(mode_gender)
    df["Gender"] = df["Gender"].astype(str)
    df["Student_ID"] = df["Student_ID"].astype(str)

    # Re-verify Performance_Category against cleaned Final_Marks
    expected_categories = df["Final_Marks"].apply(assign_performance_category)
    category_mismatches_fixed = int((df["Performance_Category"].astype(str) != expected_categories).sum())
    df["Performance_Category"] = expected_categories

    # 4. Sort deterministically by Student_ID and reorder columns
    df = df.sort_values("Student_ID").reset_index(drop=True)
    df = df[COLUMNS]

    missing_after = {col: int(cnt) for col, cnt in df.isna().sum().items()}

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "exact_duplicates_detected": exact_dups_before,
        "student_id_duplicates_removed": id_dups_before,
        "rows_removed_by_deduplication": raw_rows - rows_after_dedup,
        "total_missing_before": total_missing_before,
        "missing_by_column_before": missing_before,
        "total_missing_after": int(sum(missing_after.values())),
        "imputation_method": "Column Median Imputation (numeric) / Mode (categorical)",
        "median_values_used": imputation_values,
        "category_mismatches_reconciled": category_mismatches_fixed,
    }
    return df, report


def run_cleaning_pipeline(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, clean it, and write cleaned CSV + JSON audit report."""
    df_raw = pd.read_csv(raw_path)
    df_clean, report = clean_student_data(df_raw)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df_clean.to_csv(clean_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return df_clean, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw student performance CSV and generate audit report."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    df_clean, report = run_cleaning_pipeline(args.input, args.output, args.report)
    print(f"Cleaned dataset saved to: {args.output}")
    print(f"Cleaning report saved to: {args.report}")
    print(
        f"Rows: {report['raw_rows']} -> {report['cleaned_rows']} | "
        f"Duplicates removed: {report['rows_removed_by_deduplication']} | "
        f"Missing fixed: {report['total_missing_before']} -> {report['total_missing_after']}"
    )
    print(f"Unique Student_IDs: {df_clean['Student_ID'].nunique()}")


if __name__ == "__main__":
    main()
