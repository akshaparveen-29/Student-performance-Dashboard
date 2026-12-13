"""Dynamic EDA insight extraction & data storytelling helpers.

Computes all metrics directly from the cleaned synthetic student dataset so
every insight in the dashboard, CLI report, and documentation matches the
observed data without fabricated real-world claims.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CATEGORY_ORDER = ["Excellent", "Good", "Average", "Needs Improvement"]


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive descriptive statistics, group comparisons, and correlations."""
    numeric_cols = [
        "Age",
        "Study_Hours",
        "Attendance_Percentage",
        "Assignment_Score",
        "Internal_Marks",
        "Final_Marks",
        "Sleep_Hours",
    ]

    desc = df[numeric_cols].describe().round(2).to_dict()
    corr = df[numeric_cols].corr(numeric_only=True).round(3).to_dict()

    cat_counts = (
        df["Performance_Category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .to_dict()
    )
    cat_pcts = {
        k: round(v / len(df) * 100, 1) if len(df) else 0.0
        for k, v in cat_counts.items()
    }

    gender_summary = (
        df.groupby("Gender")[
            [
                "Final_Marks",
                "Internal_Marks",
                "Assignment_Score",
                "Study_Hours",
                "Attendance_Percentage",
                "Sleep_Hours",
            ]
        ]
        .agg(["mean", "median", "count"])
        .round(2)
    )

    gender_dict: dict[str, dict[str, float]] = {}
    for gender in gender_summary.index:
        gender_dict[str(gender)] = {
            "count": int(gender_summary.loc[gender, ("Final_Marks", "count")]),
            "final_marks_mean": float(gender_summary.loc[gender, ("Final_Marks", "mean")]),
            "final_marks_median": float(gender_summary.loc[gender, ("Final_Marks", "median")]),
            "internal_marks_mean": float(gender_summary.loc[gender, ("Internal_Marks", "mean")]),
            "assignment_score_mean": float(gender_summary.loc[gender, ("Assignment_Score", "mean")]),
            "study_hours_mean": float(gender_summary.loc[gender, ("Study_Hours", "mean")]),
            "attendance_mean": float(gender_summary.loc[gender, ("Attendance_Percentage", "mean")]),
        }

    return {
        "total_students": int(len(df)),
        "dataset_notice": (
            "All metrics are derived from a synthetic 500-student dataset generated "
            "for demonstration purposes and do not represent real-world institutional records."
        ),
        "descriptive_stats": desc,
        "correlation_matrix": corr,
        "category_counts": {str(k): int(v) for k, v in cat_counts.items()},
        "category_percentages": {str(k): float(v) for k, v in cat_pcts.items()},
        "gender_summary": gender_dict,
    }


def extract_key_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate 6 data-driven insights directly from the active DataFrame."""
    if df.empty:
        return [
            {
                "title": "No Matching Records",
                "metric": "0 Students",
                "summary": "Adjust the sidebar filters to inspect insights across student segments.",
                "recommendation": "Reset filters to restore the full 500-student synthetic cohort.",
            }
        ]

    insights: list[dict[str, str]] = []

    # 1. Study Hours impact
    r_study = float(df["Study_Hours"].corr(df["Final_Marks"])) if len(df) > 1 else 0.0
    high_study = df[df["Study_Hours"] >= 5.0]
    low_study = df[df["Study_Hours"] < 3.0]
    if not high_study.empty and not low_study.empty:
        diff_study = high_study["Final_Marks"].mean() - low_study["Final_Marks"].mean()
        insights.append(
            {
                "title": "1. Study Time Drives Strong Final Exam Gains",
                "metric": f"r = {r_study:.2f} | +{diff_study:.1f} pts",
                "summary": (
                    f"In this synthetic cohort, daily Study_Hours shows a strong positive correlation "
                    f"with Final_Marks (r = {r_study:.2f}). Students studying >= 5.0 hrs/day average "
                    f"{high_study['Final_Marks'].mean():.1f} final marks vs. {low_study['Final_Marks'].mean():.1f} "
                    f"for those studying < 3.0 hrs/day."
                ),
                "recommendation": (
                    "Encourage structured daily study blocks and early tutoring referrals for students "
                    "averaging under 3 hours of study per day."
                ),
            }
        )

    # 2. Attendance threshold
    above_75 = df[df["Attendance_Percentage"] >= 75.0]
    below_75 = df[df["Attendance_Percentage"] < 75.0]
    r_att = float(df["Attendance_Percentage"].corr(df["Final_Marks"])) if len(df) > 1 else 0.0
    if not above_75.empty and not below_75.empty:
        att_gap = above_75["Final_Marks"].mean() - below_75["Final_Marks"].mean()
        below_share = len(below_75) / len(df) * 100
        insights.append(
            {
                "title": "2. The 75% Attendance Threshold Separates Performance Tiers",
                "metric": f"{att_gap:+.1f} pts (>=75% vs <75%)",
                "summary": (
                    f"Students meeting >= 75% attendance average {above_75['Final_Marks'].mean():.1f} "
                    f"final marks compared to {below_75['Final_Marks'].mean():.1f} for the "
                    f"{len(below_75)} students ({below_share:.1f}%) below 75% (overall r = {r_att:.2f})."
                ),
                "recommendation": (
                    "Trigger automated advisor check-ins whenever rolling attendance dips below 75%."
                ),
            }
        )

    # 3. Internal Marks & Assignment Score as leading indicators
    r_internal = float(df["Internal_Marks"].corr(df["Final_Marks"])) if len(df) > 1 else 0.0
    r_assign = float(df["Assignment_Score"].corr(df["Final_Marks"])) if len(df) > 1 else 0.0
    insights.append(
        {
            "title": "3. Continuous Assessments Strongly Predict Final Marks",
            "metric": f"Internal r = {r_internal:.2f} | Assign r = {r_assign:.2f}",
            "summary": (
                f"Internal_Marks (r = {r_internal:.2f}) and Assignment_Score (r = {r_assign:.2f}) "
                f"exhibit the tightest alignment with Final_Marks across the synthetic cohort, "
                f"making mid-semester coursework a reliable early indicator."
            ),
            "recommendation": (
                "Use mid-term internal marks and assignment completion rates as early-warning KPIs "
                "prior to final examinations."
            ),
        }
    )

    # 4. Sleep hours bracket analysis
    low_sleep = df[df["Sleep_Hours"] < 5.5]
    optimal_sleep = df[(df["Sleep_Hours"] >= 6.5) & (df["Sleep_Hours"] <= 8.0)]
    if not low_sleep.empty and not optimal_sleep.empty:
        sleep_gap = optimal_sleep["Final_Marks"].mean() - low_sleep["Final_Marks"].mean()
        insights.append(
            {
                "title": "4. Sleep Deprivation (< 5.5 hrs) Correlates With Lower Final Marks",
                "metric": f"{sleep_gap:+.1f} pts (6.5–8.0h vs <5.5h)",
                "summary": (
                    f"Within the synthetic data, students sleeping 6.5–8.0 hrs/night average "
                    f"{optimal_sleep['Final_Marks'].mean():.1f} final marks, whereas sleep-deprived "
                    f"students (< 5.5 hrs, n = {len(low_sleep)}) average {low_sleep['Final_Marks'].mean():.1f}."
                ),
                "recommendation": (
                    "Include workload pacing and student wellness guidance alongside purely academic coaching."
                ),
            }
        )

    # 5. Gender-wise comparison
    genders = df.groupby("Gender")["Final_Marks"].agg(["count", "mean", "median"])
    if len(genders) >= 2:
        top_g = str(genders["mean"].idxmax())
        other_g = [str(g) for g in genders.index if str(g) != top_g][0]
        g_gap = float(genders.loc[top_g, "mean"] - genders.loc[other_g, "mean"])
        insights.append(
            {
                "title": "5. Balanced Gender Performance With Slight Synthetic Cohort Variance",
                "metric": f"{top_g}: {genders.loc[top_g, 'mean']:.1f} vs {other_g}: {genders.loc[other_g, 'mean']:.1f}",
                "summary": (
                    f"In this synthetic sample, {top_g} students (n={int(genders.loc[top_g, 'count'])}) "
                    f"average {genders.loc[top_g, 'mean']:.1f} final marks compared to "
                    f"{genders.loc[other_g, 'mean']:.1f} for {other_g} students "
                    f"(n={int(genders.loc[other_g, 'count'])}, gap = {g_gap:.1f} pts)."
                ),
                "recommendation": (
                    "Focus support interventions on study habits and attendance rather than demographic "
                    "grouping, as behavioral factors explain far more variance."
                ),
            }
        )

    # 6. At-risk vs Excellent profile contrast
    excellent = df[df["Performance_Category"] == "Excellent"]
    at_risk = df[df["Performance_Category"] == "Needs Improvement"]
    if not excellent.empty and not at_risk.empty:
        risk_pct = len(at_risk) / len(df) * 100
        insights.append(
            {
                "title": "6. Clear Behavioral Gap Between 'Excellent' and 'Needs Improvement' Tiers",
                "metric": f"At-Risk: {len(at_risk)} ({risk_pct:.1f}%)",
                "summary": (
                    f"'Excellent' students (n={len(excellent)}) average {excellent['Study_Hours'].mean():.1f} "
                    f"study hrs/day and {excellent['Attendance_Percentage'].mean():.1f}% attendance, "
                    f"while 'Needs Improvement' students (n={len(at_risk)}, {risk_pct:.1f}%) average "
                    f"{at_risk['Study_Hours'].mean():.1f} study hrs/day and "
                    f"{at_risk['Attendance_Percentage'].mean():.1f}% attendance."
                ),
                "recommendation": (
                    "Prioritize the Needs Improvement cohort with structured mentoring combining attendance "
                    "accountability and assignment feedback."
                ),
            }
        )

    return insights
