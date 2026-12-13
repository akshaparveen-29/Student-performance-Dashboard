"""End-to-end execution script for Student Performance & Academic Analytics.

Runs:
1. Synthetic dataset generation -> data/raw_student_performance.csv
2. Data cleaning & audit -> data/cleaned_student_performance.csv & outputs/cleaning_report.json
3. EDA & static Matplotlib/Seaborn charts -> outputs/eda_summary.json & outputs/charts/*.png
"""

from __future__ import annotations

from src.data_cleaning import DEFAULT_CLEAN_PATH, DEFAULT_RAW_PATH, DEFAULT_REPORT_PATH, run_cleaning_pipeline
from src.generate_dataset import generate_synthetic_students, save_dataset
from src.insights import extract_key_insights
from src.visualizations import DEFAULT_CHARTS_DIR, DEFAULT_EDA_PATH, run_eda_and_export


def main() -> None:
    print("Step 1/3: Generating synthetic student dataset...")
    df_raw = generate_synthetic_students(n_students=500, seed=42, inject_quality_issues=True)
    save_dataset(df_raw, DEFAULT_RAW_PATH)
    print(f"  Saved raw dataset ({len(df_raw)} rows) -> {DEFAULT_RAW_PATH}")

    print("Step 2/3: Running data cleaning & preprocessing...")
    df_clean, report = run_cleaning_pipeline(
        raw_path=DEFAULT_RAW_PATH,
        clean_path=DEFAULT_CLEAN_PATH,
        report_path=DEFAULT_REPORT_PATH,
    )
    print(
        f"  Cleaned rows: {report['cleaned_rows']} | "
        f"Duplicates removed: {report['rows_removed_by_deduplication']} | "
        f"Missing fixed: {report['total_missing_before']} -> {report['total_missing_after']}"
    )

    print("Step 3/3: Computing EDA summary & exporting Matplotlib/Seaborn charts...")
    _, chart_paths = run_eda_and_export(
        clean_path=DEFAULT_CLEAN_PATH,
        charts_dir=DEFAULT_CHARTS_DIR,
        eda_path=DEFAULT_EDA_PATH,
    )
    print(f"  Exported {len(chart_paths)} charts -> {DEFAULT_CHARTS_DIR}")

    print("\nKey Insights Preview (Synthetic Cohort):")
    for insight in extract_key_insights(df_clean):
        print(f"  - {insight['title']} [{insight['metric']}]")


if __name__ == "__main__":
    main()
