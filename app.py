"""Interactive Streamlit Dashboard: Student Performance & Academic Analytics.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_cleaning import (
    DEFAULT_CLEAN_PATH,
    DEFAULT_RAW_PATH,
    DEFAULT_REPORT_PATH,
    run_cleaning_pipeline,
)
from src.generate_dataset import generate_synthetic_students, save_dataset
from src.insights import CATEGORY_ORDER, extract_key_insights
from src.visualizations import (
    DEFAULT_CHARTS_DIR,
    DEFAULT_EDA_PATH,
    plotly_attendance_histogram,
    plotly_category_pie,
    plotly_correlation_heatmap,
    plotly_gender_comparison,
    plotly_performance_bar,
    plotly_sleep_analysis,
    plotly_study_vs_final_scatter,
    run_eda_and_export,
)

st.set_page_config(
    page_title="Student Performance & Academic Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.28);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.10), rgba(16, 185, 129, 0.08));
        margin-bottom: 1rem;
    }
    .hero-banner h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .hero-banner p {
        margin: 0;
        opacity: 0.88;
        font-size: 0.95rem;
    }
    .synthetic-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.45);
        margin-bottom: 0.55rem;
    }
    .insight-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.06);
        margin-bottom: 0.85rem;
    }
    .insight-metric {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.35);
        margin-bottom: 0.45rem;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, dict]:
    """Ensure pipeline artifacts exist, then load cleaned CSV and audit report."""
    if not DEFAULT_RAW_PATH.exists():
        raw_df = generate_synthetic_students(n_students=500, seed=42, inject_quality_issues=True)
        save_dataset(raw_df, DEFAULT_RAW_PATH)

    if not DEFAULT_CLEAN_PATH.exists() or not DEFAULT_REPORT_PATH.exists():
        run_cleaning_pipeline(DEFAULT_RAW_PATH, DEFAULT_CLEAN_PATH, DEFAULT_REPORT_PATH)

    if not DEFAULT_CHARTS_DIR.exists() or not list(DEFAULT_CHARTS_DIR.glob("*.png")):
        run_eda_and_export(DEFAULT_CLEAN_PATH, DEFAULT_CHARTS_DIR, DEFAULT_EDA_PATH)

    df = pd.read_csv(DEFAULT_CLEAN_PATH)
    report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
    return df, report


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filter controls and return the filtered DataFrame."""
    st.sidebar.header("Dashboard Filters")
    st.sidebar.caption("Filter the 500-student synthetic cohort in real time.")

    genders = sorted(df["Gender"].unique().tolist())
    selected_genders = st.sidebar.multiselect(
        "Gender",
        options=genders,
        default=genders,
    )

    available_cats = [c for c in CATEGORY_ORDER if c in df["Performance_Category"].unique()]
    selected_categories = st.sidebar.multiselect(
        "Performance Category",
        options=available_cats,
        default=available_cats,
    )

    age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
    age_range = st.sidebar.slider("Age Range", age_min, age_max, (age_min, age_max))

    study_min, study_max = float(df["Study_Hours"].min()), float(df["Study_Hours"].max())
    study_range = st.sidebar.slider(
        "Daily Study Hours",
        min_value=study_min,
        max_value=study_max,
        value=(study_min, study_max),
        step=0.5,
    )

    att_min, att_max = float(df["Attendance_Percentage"].min()), float(df["Attendance_Percentage"].max())
    att_range = st.sidebar.slider(
        "Attendance Percentage (%)",
        min_value=att_min,
        max_value=att_max,
        value=(att_min, att_max),
        step=1.0,
    )

    sleep_min, sleep_max = float(df["Sleep_Hours"].min()), float(df["Sleep_Hours"].max())
    sleep_range = st.sidebar.slider(
        "Sleep Hours / Night",
        min_value=sleep_min,
        max_value=sleep_max,
        value=(sleep_min, sleep_max),
        step=0.5,
    )

    student_search = st.sidebar.text_input("Search Student ID (optional)", placeholder="e.g. STU0042").strip().upper()

    mask = (
        df["Gender"].isin(selected_genders)
        & df["Performance_Category"].isin(selected_categories)
        & df["Age"].between(age_range[0], age_range[1])
        & df["Study_Hours"].between(study_range[0], study_range[1])
        & df["Attendance_Percentage"].between(att_range[0], att_range[1])
        & df["Sleep_Hours"].between(sleep_range[0], sleep_range[1])
    )
    if student_search:
        mask = mask & df["Student_ID"].str.upper().str.contains(student_search, na=False)

    filtered = df[mask].copy()

    st.sidebar.divider()
    st.sidebar.metric("Filtered Students", f"{len(filtered)} / {len(df)}")
    st.sidebar.info(
        "Synthetic Data Notice: All records are artificially generated for internship "
        "analytics demonstration and do not represent real students."
    )
    return filtered


def render_kpi_row(filtered: pd.DataFrame, full_df: pd.DataFrame) -> None:
    """Render top-level academic KPI cards with cohort comparison deltas."""
    c1, c2, c3, c4, c5 = st.columns(5)

    if filtered.empty:
        c1.metric("Students Selected", "0")
        c2.metric("Avg Final Marks", "—")
        c3.metric("Avg Attendance", "—")
        c4.metric("Avg Study Hours", "—")
        c5.metric("Excellent Tier Share", "—")
        return

    avg_final = filtered["Final_Marks"].mean()
    base_final = full_df["Final_Marks"].mean()

    avg_att = filtered["Attendance_Percentage"].mean()
    base_att = full_df["Attendance_Percentage"].mean()

    avg_study = filtered["Study_Hours"].mean()
    base_study = full_df["Study_Hours"].mean()

    exc_share = (filtered["Performance_Category"] == "Excellent").mean() * 100
    base_exc = (full_df["Performance_Category"] == "Excellent").mean() * 100

    c1.metric(
        "Students Selected",
        f"{len(filtered)}",
        delta=f"{len(filtered) / len(full_df) * 100:.1f}% of cohort",
        delta_color="off",
    )
    c2.metric(
        "Avg Final Marks",
        f"{avg_final:.1f} / 100",
        delta=f"{avg_final - base_final:+.1f} vs all",
    )
    c3.metric(
        "Avg Attendance",
        f"{avg_att:.1f}%",
        delta=f"{avg_att - base_att:+.1f}% vs all",
    )
    c4.metric(
        "Avg Study Hours",
        f"{avg_study:.1f} hrs/day",
        delta=f"{avg_study - base_study:+.1f} hrs vs all",
    )
    c5.metric(
        "Excellent Tier Share",
        f"{exc_share:.1f}%",
        delta=f"{exc_share - base_exc:+.1f} pts vs all",
    )


def render_overview_tab(filtered: pd.DataFrame) -> None:
    """Render interactive Plotly charts and at-risk student watchlist."""
    if filtered.empty:
        st.warning("No students match the selected filters. Broaden your sidebar filters to view visualizations.")
        return

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.plotly_chart(plotly_performance_bar(filtered), width="stretch")
    with row1_col2:
        st.plotly_chart(plotly_category_pie(filtered), width="stretch")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.plotly_chart(plotly_study_vs_final_scatter(filtered), width="stretch")
    with row2_col2:
        st.plotly_chart(plotly_attendance_histogram(filtered), width="stretch")

    row3_col1, row3_col2 = st.columns(2)
    with row3_col1:
        st.plotly_chart(plotly_gender_comparison(filtered), width="stretch")
    with row3_col2:
        st.plotly_chart(plotly_correlation_heatmap(filtered), width="stretch")

    row4_col1, row4_col2 = st.columns([1.05, 1.25])
    with row4_col1:
        st.plotly_chart(plotly_sleep_analysis(filtered), width="stretch")
    with row4_col2:
        st.subheader("Early-Warning Watchlist (At-Risk Students)")
        st.caption("Students in the filtered selection with Final Marks < 50 or Attendance < 75%.")
        watchlist = filtered[
            (filtered["Final_Marks"] < 50.0) | (filtered["Attendance_Percentage"] < 75.0)
        ][
            [
                "Student_ID",
                "Gender",
                "Study_Hours",
                "Attendance_Percentage",
                "Internal_Marks",
                "Final_Marks",
                "Performance_Category",
            ]
        ].sort_values("Final_Marks")
        st.dataframe(watchlist, width="stretch", height=330, hide_index=True)


def render_storytelling_tab(filtered: pd.DataFrame) -> None:
    """Render structured data storytelling and dynamic insight cards."""
    st.subheader("Data Storytelling: What Drives Academic Outcomes in This Synthetic Cohort?")
    st.markdown(
        """
        > **Methodological Note:** All findings below are computed dynamically from the **synthetic 500-student
        > dataset** generated for this project. They illustrate realistic analytical storytelling techniques—not
        > empirical real-world claims.

        Across the cohort, student performance emerges from the interplay of **consistent daily study**,
        **classroom attendance discipline**, and **continuous assessment momentum** rather than demographic traits:

        1. **Effort Compounds Across Assessments:** Students who maintain higher daily study hours build stronger
           assignment scores and internal marks, which in turn carry over into final examination performance.
        2. **Attendance Acts as a Guardrail:** Falling below the 75% attendance mark is strongly associated with
           lower final scores, making rolling attendance tracking a practical early-warning trigger.
        3. **Wellness Supports Consistency:** Severe sleep deprivation (< 5.5 hours/night) coincides with lower
           academic scores, reinforcing the value of balanced study schedules.
        """
    )

    st.divider()
    st.subheader("Key Analytical Insights & Recommended Actions")

    insights = extract_key_insights(filtered)
    left_col, right_col = st.columns(2)
    for idx, item in enumerate(insights):
        target_col = left_col if idx % 2 == 0 else right_col
        with target_col:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-metric">{item['metric']}</div>
                    <h4 style="margin: 0.2rem 0 0.45rem 0;">{item['title']}</h4>
                    <p style="margin: 0 0 0.55rem 0; font-size: 0.93rem;">{item['summary']}</p>
                    <p style="margin: 0; font-size: 0.88rem; opacity: 0.85;">
                        <strong>Decision Support:</strong> {item['recommendation']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_cleaning_tab(report: dict) -> None:
    """Display data cleaning methodology and raw-vs-clean audit metrics."""
    st.subheader("Data Quality Audit & Preprocessing Pipeline")
    st.markdown(
        "The raw synthetic CSV intentionally includes controlled missing values and duplicate records "
        "to demonstrate end-to-end preprocessing prior to visualization."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw CSV Rows", report["raw_rows"])
    m2.metric("Cleaned Unique Students", report["cleaned_rows"])
    m3.metric("Duplicates Removed", report["rows_removed_by_deduplication"])
    m4.metric(
        "Missing Values Resolved",
        f"{report['total_missing_before']} → {report['total_missing_after']}",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Missing Values & Median Imputation Summary**")
        missing_df = pd.DataFrame(
            [
                {
                    "Column": col,
                    "Missing Before": cnt,
                    "Imputed Median": (
                        f"{report['median_values_used'][col]:.1f}"
                        if col in report["median_values_used"]
                        else "—"
                    ),
                }
                for col, cnt in report["missing_by_column_before"].items()
            ]
        )
        st.dataframe(missing_df, width="stretch", hide_index=True)

    with col_b:
        st.markdown("**Preprocessing Rules Applied**")
        st.markdown(
            f"""
            - **Deduplication:** Removed `{report['exact_duplicates_detected']}` exact duplicate rows
              and `{report['student_id_duplicates_removed']}` duplicate `Student_ID` entries (`keep="first"`).
            - **Missing Value Strategy:** `{report['imputation_method']}`.
            - **Domain Bounds Validation:** Clipped percentages to `[0, 100]` and hours to valid daily bounds.
            - **Label Integrity:** Reconciled `{report['category_mismatches_reconciled']}` `Performance_Category`
              labels against cleaned `Final_Marks` thresholds (`Excellent >= 80`, `Good 65–79.9`,
              `Average 50–64.9`, `Needs Improvement < 50`).
            """
        )


def render_gallery_and_data_tab(filtered: pd.DataFrame) -> None:
    """Display static Matplotlib/Seaborn PNG exports and searchable student table."""
    st.subheader("Publication-Ready Static Charts (Matplotlib & Seaborn)")
    chart_files = sorted(DEFAULT_CHARTS_DIR.glob("*.png"))
    if chart_files:
        for i in range(0, len(chart_files), 2):
            cols = st.columns(2)
            for offset, col in enumerate(cols):
                if i + offset < len(chart_files):
                    img_path = chart_files[i + offset]
                    with col:
                        st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), width="stretch")
    else:
        st.info("Run `python -m src.visualizations` to generate static PNG charts.")

    st.divider()
    st.subheader("Filtered Student Records Explorer")
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_student_performance.csv",
        mime="text/csv",
    )
    st.dataframe(filtered, width="stretch", height=380, hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    df_clean, cleaning_report = load_dashboard_data()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="synthetic-badge">Synthetic Dataset (500 Students) • Data Visualization Internship Project</div>
            <h1>🎓 Student Performance & Academic Analytics Dashboard</h1>
            <p>
                Interactive exploratory analytics linking study habits, attendance, continuous assessments,
                sleep patterns, and final academic outcomes to support data-driven advising.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtered_df = apply_sidebar_filters(df_clean)
    render_kpi_row(filtered_df, df_clean)
    st.markdown("")

    tab_overview, tab_story, tab_cleaning, tab_gallery = st.tabs(
        [
            "📊 Interactive Analytics",
            "📖 Data Storytelling & Insights",
            "🧹 Data Cleaning Audit",
            "🖼️ Static Charts & Data Explorer",
        ]
    )

    with tab_overview:
        render_overview_tab(filtered_df)
    with tab_story:
        render_storytelling_tab(filtered_df)
    with tab_cleaning:
        render_cleaning_tab(cleaning_report)
    with tab_gallery:
        render_gallery_and_data_tab(filtered_df)


if __name__ == "__main__":
    main()
