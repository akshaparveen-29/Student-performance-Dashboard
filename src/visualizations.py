"""EDA statistics, Matplotlib/Seaborn static charts, and Plotly interactive charts.

Produces all 6+ required visualizations in both publication-ready static PNG
format (via Matplotlib/Seaborn) and interactive web format (via Plotly) for the
Streamlit dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.insights import CATEGORY_ORDER, compute_eda_summary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "data" / "cleaned_student_performance.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
DEFAULT_EDA_PATH = PROJECT_ROOT / "outputs" / "eda_summary.json"

CATEGORY_COLORS: dict[str, str] = {
    "Excellent": "#10B981",          # Emerald
    "Good": "#3B82F6",               # Blue
    "Average": "#F59E0B",            # Amber
    "Needs Improvement": "#EF4444",  # Coral Red
}

GENDER_COLORS: dict[str, str] = {
    "Female": "#6366F1",             # Indigo
    "Male": "#0EA5E9",               # Sky Blue
}

NUMERIC_FEATURES = [
    "Age",
    "Study_Hours",
    "Attendance_Percentage",
    "Assignment_Score",
    "Internal_Marks",
    "Final_Marks",
    "Sleep_Hours",
]


def _configure_matplotlib_style() -> None:
    """Apply clean, modern styling to Matplotlib/Seaborn figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#E2E8F0",
            "axes.labelcolor": "#1E293B",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "text.color": "#0F172A",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )


def generate_static_charts(
    df: pd.DataFrame, charts_dir: Path = DEFAULT_CHARTS_DIR
) -> list[Path]:
    """Generate and save all static Matplotlib/Seaborn charts to disk."""
    _configure_matplotlib_style()
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # ------------------------------------------------------------------
    # 1. Student Performance Bar Chart
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=180)
    counts = (
        df["Performance_Category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
    )
    avg_marks = (
        df.groupby("Performance_Category")["Final_Marks"]
        .mean()
        .reindex(CATEGORY_ORDER, fill_value=0.0)
    )
    bar_df = pd.DataFrame(
        {
            "Category": counts.index,
            "Count": counts.values,
            "Avg_Final": avg_marks.values,
        }
    )
    sns.barplot(
        data=bar_df,
        x="Category",
        y="Count",
        hue="Category",
        palette=CATEGORY_COLORS,
        legend=False,
        ax=ax,
        edgecolor="#0F172A",
        linewidth=0.5,
    )
    total = len(df)
    for idx, row in bar_df.iterrows():
        pct = row["Count"] / total * 100 if total else 0.0
        ax.text(
            idx,
            row["Count"] + max(counts.max() * 0.02, 2),
            f"{int(row['Count'])} ({pct:.1f}%)\nAvg: {row['Avg_Final']:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_ylim(0, counts.max() * 1.22 if counts.max() > 0 else 10)
    ax.set_title("Student Performance Distribution Across Categories (Synthetic Cohort, n=500)")
    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    sns.despine(ax=ax)
    fig.tight_layout()
    p1 = charts_dir / "01_student_performance_bar.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # ------------------------------------------------------------------
    # 2. Study Hours vs Final Marks Scatter Plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=180)
    for cat in CATEGORY_ORDER:
        sub = df[df["Performance_Category"] == cat]
        ax.scatter(
            sub["Study_Hours"],
            sub["Final_Marks"],
            label=cat,
            color=CATEGORY_COLORS[cat],
            alpha=0.78,
            s=46,
            edgecolors="#FFFFFF",
            linewidth=0.5,
        )
    slope, intercept = np.polyfit(df["Study_Hours"], df["Final_Marks"], 1)
    x_line = np.linspace(df["Study_Hours"].min(), df["Study_Hours"].max(), 100)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="#0F172A",
        linestyle="--",
        linewidth=2.0,
        label=f"OLS Trend (slope={slope:.2f})",
    )
    corr_val = df["Study_Hours"].corr(df["Final_Marks"])
    ax.annotate(
        f"Pearson r = {corr_val:.3f}",
        xy=(0.03, 0.92),
        xycoords="axes fraction",
        fontsize=10.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax.set_title("Study Hours vs. Final Marks by Performance Category")
    ax.set_xlabel("Daily Study Hours")
    ax.set_ylabel("Final Marks (0–100)")
    ax.legend(title="Performance Tier", frameon=True, loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    p2 = charts_dir / "02_study_hours_vs_final_marks_scatter.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # ------------------------------------------------------------------
    # 3. Attendance Distribution Histogram
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=180)
    sns.histplot(
        df["Attendance_Percentage"],
        bins=20,
        kde=True,
        color="#3B82F6",
        alpha=0.65,
        edgecolor="#FFFFFF",
        ax=ax,
    )
    mean_att = df["Attendance_Percentage"].mean()
    median_att = df["Attendance_Percentage"].median()
    ax.axvline(mean_att, color="#0F172A", linestyle="--", linewidth=1.8, label=f"Mean: {mean_att:.1f}%")
    ax.axvline(median_att, color="#10B981", linestyle="-.", linewidth=1.8, label=f"Median: {median_att:.1f}%")
    ax.axvline(75.0, color="#EF4444", linestyle=":", linewidth=2.0, label="75% Threshold")
    ax.set_title("Attendance Percentage Distribution With Threshold Marker")
    ax.set_xlabel("Attendance Percentage (%)")
    ax.set_ylabel("Student Count")
    ax.legend(frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    p3 = charts_dir / "03_attendance_distribution_histogram.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # ------------------------------------------------------------------
    # 4. Gender-Wise Performance Comparison
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=180)
    melted = df.melt(
        id_vars="Gender",
        value_vars=["Assignment_Score", "Internal_Marks", "Final_Marks"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "Assignment_Score": "Assignment Score",
        "Internal_Marks": "Internal Marks",
        "Final_Marks": "Final Marks",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Gender",
        palette=GENDER_COLORS,
        errorbar=None,
        ax=axes[0],
        edgecolor="#0F172A",
        linewidth=0.4,
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f", padding=3, fontsize=8.5)
    axes[0].set_ylim(0, 95)
    axes[0].set_title("Mean Scores by Gender")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean Score (0–100)")
    axes[0].legend(title="Gender", frameon=True)

    sns.boxplot(
        data=df,
        x="Gender",
        y="Final_Marks",
        hue="Gender",
        palette=GENDER_COLORS,
        legend=False,
        width=0.48,
        ax=axes[1],
    )
    axes[1].set_title("Final Marks Spread by Gender")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Final Marks (0–100)")
    for ax in axes:
        sns.despine(ax=ax)
    fig.suptitle("Gender-Wise Academic Performance Comparison (Synthetic Dataset)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    p4 = charts_dir / "04_gender_performance_comparison.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # ------------------------------------------------------------------
    # 5. Performance Category Pie / Donut Chart
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=180)
    pie_counts = counts[counts > 0]
    colors = [CATEGORY_COLORS[c] for c in pie_counts.index]
    wedges, texts, autotexts = ax.pie(
        pie_counts.values,
        labels=pie_counts.index,
        colors=colors,
        autopct=lambda pct: f"{pct:.1f}%\n({int(round(pct * total / 100))})",
        startangle=135,
        pctdistance=0.76,
        wedgeprops={"width": 0.52, "edgecolor": "#FFFFFF", "linewidth": 2.2},
        textprops={"fontsize": 10, "color": "#0F172A"},
    )
    for autotext in autotexts:
        autotext.set_color("#FFFFFF")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(9.2)
    ax.text(0, 0, f"Total\n{total}\nStudents", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.set_title("Performance Category Share (Synthetic Cohort)")
    fig.tight_layout()
    p5 = charts_dir / "05_performance_category_pie.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # ------------------------------------------------------------------
    # 6. Correlation Heatmap
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.0, 6.8), dpi=180)
    corr_matrix = df[NUMERIC_FEATURES].corr(numeric_only=True)
    nice_names = {
        "Age": "Age",
        "Study_Hours": "Study Hours",
        "Attendance_Percentage": "Attendance %",
        "Assignment_Score": "Assignment Score",
        "Internal_Marks": "Internal Marks",
        "Final_Marks": "Final Marks",
        "Sleep_Hours": "Sleep Hours",
    }
    corr_display = corr_matrix.rename(index=nice_names, columns=nice_names)
    sns.heatmap(
        corr_display,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.82, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Academic & Lifestyle Metrics)")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    p6 = charts_dir / "06_correlation_heatmap.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p6)

    # ------------------------------------------------------------------
    # 7. Bonus EDA Chart: Sleep Brackets vs Final Marks
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=180)
    sleep_df = df.copy()
    sleep_df["Sleep_Bracket"] = pd.cut(
        sleep_df["Sleep_Hours"],
        bins=[0, 5.49, 6.49, 8.0, 24],
        labels=["< 5.5 hrs\n(Deprived)", "5.5–6.5 hrs\n(Moderate)", "6.5–8.0 hrs\n(Optimal)", "> 8.0 hrs\n(Extended)"],
    )
    sns.boxplot(
        data=sleep_df,
        x="Sleep_Bracket",
        y="Final_Marks",
        hue="Sleep_Bracket",
        palette=["#EF4444", "#F59E0B", "#10B981", "#3B82F6"],
        legend=False,
        width=0.52,
        ax=ax,
    )
    ax.set_title("Final Marks Across Sleep Duration Brackets (Synthetic Cohort)")
    ax.set_xlabel("Average Nightly Sleep Bracket")
    axes_y = ax.set_ylabel("Final Marks (0–100)")
    _ = axes_y
    sns.despine(ax=ax)
    fig.tight_layout()
    p7 = charts_dir / "07_sleep_hours_analysis.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p7)

    return saved_paths


# ======================================================================
# Interactive Plotly Visualizations (for Streamlit Dashboard)
# ======================================================================

def _apply_plotly_theme(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    """Apply consistent clean styling to Plotly charts."""
    fig.update_layout(
        title={"text": title, "font": {"size": 16}},
        height=height,
        margin={"l": 35, "r": 25, "t": 55, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, sans-serif", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.25)", zeroline=False)
    return fig


def plotly_performance_bar(df: pd.DataFrame) -> go.Figure:
    """Interactive bar chart of student counts and average final marks by tier."""
    grouped = (
        df.groupby("Performance_Category", observed=False)
        .agg(Students=("Student_ID", "count"), Avg_Final=("Final_Marks", "mean"))
        .reindex(CATEGORY_ORDER)
        .fillna({"Students": 0, "Avg_Final": 0.0})
        .reset_index()
    )
    total = max(int(grouped["Students"].sum()), 1)
    grouped["Share"] = (grouped["Students"] / total * 100).round(1)

    fig = px.bar(
        grouped,
        x="Performance_Category",
        y="Students",
        color="Performance_Category",
        color_discrete_map=CATEGORY_COLORS,
        text=grouped.apply(
            lambda r: f"{int(r['Students'])} ({r['Share']:.1f}%)", axis=1
        ),
        custom_data=["Avg_Final", "Share"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Students: %{y} (%{customdata[1]:.1f}%)<br>"
            "Avg Final Marks: %{customdata[0]:.1f}<extra></extra>"
        ),
    )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, max(grouped["Students"].max() * 1.18, 10)], title="Students")
    fig.update_xaxes(title="Performance Category")
    return _apply_plotly_theme(fig, "Student Performance Distribution")


def plotly_study_vs_final_scatter(df: pd.DataFrame) -> go.Figure:
    """Interactive scatter plot of Study Hours vs Final Marks with OLS line."""
    fig = px.scatter(
        df,
        x="Study_Hours",
        y="Final_Marks",
        color="Performance_Category",
        category_orders={"Performance_Category": CATEGORY_ORDER},
        color_discrete_map=CATEGORY_COLORS,
        hover_data={
            "Student_ID": True,
            "Gender": True,
            "Attendance_Percentage": ":.1f",
            "Internal_Marks": ":.1f",
            "Sleep_Hours": ":.1f",
        },
        opacity=0.82,
    )
    if len(df) >= 2 and df["Study_Hours"].nunique() > 1:
        slope, intercept = np.polyfit(df["Study_Hours"], df["Final_Marks"], 1)
        x_vals = np.linspace(df["Study_Hours"].min(), df["Study_Hours"].max(), 80)
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=slope * x_vals + intercept,
                mode="lines",
                name=f"Trendline (slope={slope:.2f})",
                line={"color": "#94A3B8", "width": 2.2, "dash": "dash"},
            )
        )
    fig.update_xaxes(title="Daily Study Hours")
    fig.update_yaxes(title="Final Marks (0–100)")
    return _apply_plotly_theme(fig, "Study Hours vs. Final Marks")


def plotly_attendance_histogram(df: pd.DataFrame) -> go.Figure:
    """Interactive histogram of attendance distribution with 75% threshold."""
    fig = px.histogram(
        df,
        x="Attendance_Percentage",
        nbins=20,
        color="Performance_Category",
        category_orders={"Performance_Category": CATEGORY_ORDER},
        color_discrete_map=CATEGORY_COLORS,
        barmode="stack",
        opacity=0.88,
    )
    if not df.empty:
        mean_att = float(df["Attendance_Percentage"].mean())
        fig.add_vline(
            x=75.0,
            line_dash="dot",
            line_color="#EF4444",
            line_width=2,
            annotation_text="75% Threshold",
            annotation_position="top left",
        )
        fig.add_vline(
            x=mean_att,
            line_dash="dash",
            line_color="#0EA5E9",
            line_width=2,
            annotation_text=f"Mean: {mean_att:.1f}%",
            annotation_position="top right",
        )
    fig.update_xaxes(title="Attendance Percentage (%)")
    fig.update_yaxes(title="Number of Students")
    return _apply_plotly_theme(fig, "Attendance Distribution")


def plotly_gender_comparison(df: pd.DataFrame) -> go.Figure:
    """Interactive grouped bar chart comparing mean academic scores by gender."""
    summary = (
        df.groupby("Gender")[["Assignment_Score", "Internal_Marks", "Final_Marks", "Attendance_Percentage"]]
        .mean()
        .round(1)
        .reset_index()
        .melt(id_vars="Gender", var_name="Metric", value_name="Average")
    )
    label_map = {
        "Assignment_Score": "Assignment Score",
        "Internal_Marks": "Internal Marks",
        "Final_Marks": "Final Marks",
        "Attendance_Percentage": "Attendance %",
    }
    summary["Metric"] = summary["Metric"].map(label_map)

    fig = px.bar(
        summary,
        x="Metric",
        y="Average",
        color="Gender",
        barmode="group",
        text="Average",
        color_discrete_map=GENDER_COLORS,
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 100], title="Mean Score / Percentage")
    fig.update_xaxes(title="")
    return _apply_plotly_theme(fig, "Gender-Wise Performance Comparison")


def plotly_category_pie(df: pd.DataFrame) -> go.Figure:
    """Interactive donut chart of Performance_Category shares."""
    counts = (
        df["Performance_Category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Performance_Category", "Students"]

    fig = px.pie(
        counts,
        names="Performance_Category",
        values="Students",
        color="Performance_Category",
        color_discrete_map=CATEGORY_COLORS,
        hole=0.48,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Students: %{value} (%{percent})<extra></extra>",
    )
    return _apply_plotly_theme(fig, "Performance Category Breakdown")


def plotly_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap across all numeric student metrics."""
    corr = df[NUMERIC_FEATURES].corr(numeric_only=True).round(2)
    nice_labels = [
        "Age",
        "Study Hours",
        "Attendance %",
        "Assignment",
        "Internal",
        "Final Marks",
        "Sleep Hours",
    ]
    fig = px.imshow(
        corr.values,
        x=nice_labels,
        y=nice_labels,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_coloraxes(colorbar_title="Pearson r")
    return _apply_plotly_theme(fig, "Correlation Heatmap of Academic & Lifestyle Features", height=460)


def plotly_sleep_analysis(df: pd.DataFrame) -> go.Figure:
    """Interactive box plot comparing Final Marks across sleep duration brackets."""
    sleep_df = df.copy()
    sleep_df["Sleep_Bracket"] = pd.cut(
        sleep_df["Sleep_Hours"],
        bins=[0, 5.49, 6.49, 8.0, 24],
        labels=["< 5.5 hrs", "5.5–6.5 hrs", "6.5–8.0 hrs", "> 8.0 hrs"],
    )
    fig = px.box(
        sleep_df,
        x="Sleep_Bracket",
        y="Final_Marks",
        color="Sleep_Bracket",
        category_orders={"Sleep_Bracket": ["< 5.5 hrs", "5.5–6.5 hrs", "6.5–8.0 hrs", "> 8.0 hrs"]},
        color_discrete_sequence=["#EF4444", "#F59E0B", "#10B981", "#3B82F6"],
        points="outliers",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Nightly Sleep Bracket")
    fig.update_yaxes(title="Final Marks (0–100)")
    return _apply_plotly_theme(fig, "Sleep Duration vs. Final Marks")


def run_eda_and_export(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    eda_path: Path = DEFAULT_EDA_PATH,
) -> tuple[dict[str, Any], list[Path]]:
    """Run full EDA summary calculation and generate all static visualizations."""
    df = pd.read_csv(clean_path)
    summary = compute_eda_summary(df)
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    chart_paths = generate_static_charts(df, charts_dir)
    return summary, chart_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run EDA and export Matplotlib/Seaborn visualizations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_EDA_PATH)
    args = parser.parse_args()

    summary, chart_paths = run_eda_and_export(args.input, args.charts_dir, args.summary)
    print(f"EDA summary saved to: {args.summary}")
    print(f"Generated {len(chart_paths)} static charts in: {args.charts_dir}")
    for path in chart_paths:
        print(f" - {path.name}")
    print("Category distribution:", summary["category_counts"])


if __name__ == "__main__":
    main()
