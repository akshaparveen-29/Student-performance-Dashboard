# Student Performance & Academic Analytics Dashboard

A complete Data Visualization Internship project that transforms synthetic student academic and lifestyle records into cleaned analytical datasets, publication-ready static visualizations, data storytelling insights, and an interactive **Streamlit + Plotly** dashboard.

> **Synthetic Data Notice:** All data in this repository (`500` unique student records) is **100% synthetic** and generated programmatically via a reproducible random seed (`seed=42`) for analytics and visualization demonstration. Observed patterns reflect the synthetic data generation model and do **not** represent real-world institutional findings.

---

## Project Objective

- Transform raw student records containing missing values and duplicate entries into a validated analytical dataset.
- Perform Exploratory Data Analysis (EDA) across study habits, attendance, continuous assessments, sleep duration, and demographic dimensions.
- Produce both static high-resolution charts (**Matplotlib & Seaborn**) and interactive web visualizations (**Plotly**).
- Communicate data-driven findings and actionable academic advising recommendations through an interactive **Streamlit** dashboard.

---

## Tech Stack

| Category | Tools & Libraries |
| --- | --- |
| Language | Python 3.14 |
| Data Processing | Pandas, NumPy |
| Static Visualization | Matplotlib, Seaborn |
| Interactive Visualization | Plotly |
| Web Dashboard | Streamlit |

---

## Project Structure

```text
.
├── app.py                              # Interactive Streamlit dashboard (KPIs, filters, tabs, storytelling)
├── run_pipeline.py                     # End-to-end runner (generate -> clean -> EDA & static charts)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Project documentation
├── data/
│   ├── raw_student_performance.csv     # Raw synthetic CSV (510 rows incl. controlled noise)
│   └── cleaned_student_performance.csv # Cleaned dataset (500 unique students, 0 missing/duplicates)
├── outputs/
│   ├── cleaning_report.json            # Structured audit log of preprocessing steps
│   ├── eda_summary.json                # Descriptive statistics, correlations, and group summaries
│   └── charts/                         # Static high-DPI Matplotlib & Seaborn PNG visualizations
│       ├── 01_student_performance_bar.png
│       ├── 02_study_hours_vs_final_marks_scatter.png
│       ├── 03_attendance_distribution_histogram.png
│       ├── 04_gender_performance_comparison.png
│       ├── 05_performance_category_pie.png
│       ├── 06_correlation_heatmap.png
│       └── 07_sleep_hours_analysis.png
└── src/
    ├── __init__.py
    ├── generate_dataset.py             # Reproducible synthetic dataset generator
    ├── data_cleaning.py                # Deduplication, median imputation, range & label validation
    ├── visualizations.py               # EDA export, Matplotlib/Seaborn charts, and Plotly builders
    └── insights.py                     # Dynamic insight extraction for CLI and dashboard storytelling
```

---

## Dataset Schema

The cleaned dataset (`data/cleaned_student_performance.csv`) contains **500 unique students** across 10 columns:

| Column | Type | Description |
| --- | --- | --- |
| `Student_ID` | String | Unique student identifier (`STU0001`–`STU0500`) |
| `Gender` | Categorical | `Female` (`255`) or `Male` (`245`) |
| `Age` | Integer | Student age (`17`–`24`, mean `19.91`) |
| `Study_Hours` | Float | Daily self-study hours (`0.5`–`9.2`, mean `3.89`) |
| `Attendance_Percentage` | Float | Class attendance rate (`52.5%`–`100.0%`, mean `80.18%`) |
| `Assignment_Score` | Float | Continuous assignment score (`28.0`–`98.6`, mean `65.27`) |
| `Internal_Marks` | Float | Internal assessment score (`32.2`–`92.2`, mean `62.96`) |
| `Final_Marks` | Float | Final examination score (`23.2`–`100.0`, mean `65.45`) |
| `Sleep_Hours` | Float | Average nightly sleep hours (`4.0`–`9.5`, mean `6.92`) |
| `Performance_Category` | Categorical | Derived from `Final_Marks`: `Excellent` (`>= 80`), `Good` (`65–79.9`), `Average` (`50–64.9`), `Needs Improvement` (`< 50`) |

---

## Methodology

### 1. Synthetic Dataset Generation (`src/generate_dataset.py`)
- Generates 500 unique synthetic student records with realistic academic relationships linking study time, attendance, assignment performance, internal marks, sleep duration, and final exam scores.
- Intentionally injects **10 duplicate rows** and **20 missing values** into `data/raw_student_performance.csv` (`510` raw rows) so the cleaning pipeline demonstrates real-world preprocessing.

### 2. Data Cleaning & Preprocessing (`src/data_cleaning.py`)
- **Whitespace & Type Standardization:** Trims string columns and enforces numeric types.
- **Deduplication:** Removes `10` duplicate rows (`10` exact / `Student_ID` duplicates), restoring `500` unique students.
- **Missing Value Imputation:** Resolves all `20` missing numeric cells (`Study_Hours`: 6, `Assignment_Score`: 5, `Internal_Marks`: 5, `Attendance_Percentage`: 3, `Sleep_Hours`: 1) using **column median imputation**.
- **Range & Category Validation:** Clips values to valid domain bounds and verifies `Performance_Category` consistency against `Final_Marks`.
- **Audit Export:** Saves `outputs/cleaning_report.json` alongside `data/cleaned_student_performance.csv`.

### 3. Exploratory Data Analysis & Visualizations (`src/visualizations.py`)
Generates **7 static Matplotlib/Seaborn PNGs** and matching **interactive Plotly charts**:
1. **Student Performance Bar Chart** — Counts, percentage shares, and average `Final_Marks` per category.
2. **Study Hours vs. Final Marks Scatter Plot** — Color-coded by performance tier with an OLS trendline (`slope = 6.09`, `r = 0.74`).
3. **Attendance Distribution Histogram** — Frequency distribution with KDE curve, cohort mean (`80.2%`), median (`80.2%`), and `75%` attendance threshold marker.
4. **Gender-Wise Performance Comparison** — Side-by-side comparison of mean `Assignment_Score`, `Internal_Marks`, `Final_Marks`, and score spread.
5. **Performance Category Donut/Pie Chart** — Cohort tier breakdown (`Good` 39.0%, `Average` 34.2%, `Excellent` 14.0%, `Needs Improvement` 12.8%).
6. **Correlation Heatmap** — Pearson correlation matrix across all 7 numeric academic and lifestyle features.
7. **Sleep Duration vs. Final Marks Box Plot** — Compares final exam distributions across `< 5.5 hrs`, `5.5–6.5 hrs`, `6.5–8.0 hrs`, and `> 8.0 hrs` brackets.

---

## Key Insights (Synthetic Cohort Results)

1. **Daily Study Time Strongly Drives Final Marks (`r = 0.74`):** Students studying `>= 5.0 hrs/day` average `+24.7` points higher on `Final_Marks` than students studying `< 3.0 hrs/day`.
2. **75% Attendance Threshold Separates Outcomes (`+15.4 pts`):** Students at or above `75%` attendance score `+15.4` final marks higher on average than those below `75%` (`r = 0.59` overall).
3. **Continuous Assessments Are Leading Predictors:** `Internal_Marks` (`r = 0.82`) and `Assignment_Score` (`r = 0.74`) have the strongest correlation with `Final_Marks`, making mid-term scores ideal early-warning indicators.
4. **Sleep Deprivation Coincides With Lower Scores (`+5.4 pts`):** Students averaging `6.5–8.0 hrs/night` score `+5.4` points higher on average than sleep-deprived peers (`< 5.5 hrs/night`).
5. **Minimal Gender Variance in Synthetic Cohort:** Mean `Final_Marks` are closely aligned (`Female`: `65.81` vs. `Male`: `65.07`), showing behavioral habits matter far more than demographic grouping.
6. **Actionable At-Risk Segment (`12.8%`):** `64` students fall into `Needs Improvement` (`Final_Marks < 50`), exhibiting markedly lower daily study hours and attendance than the `70` `Excellent` (`14.0%`) students.

---

## How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Data & Visualization Pipeline
```bash
python run_pipeline.py
```
*(Or run individual modules sequentially:)*
```bash
python -m src.generate_dataset
python -m src.data_cleaning
python -m src.visualizations
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).
