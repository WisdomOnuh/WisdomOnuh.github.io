"""
Patient satisfaction with nursing care: survey analysis

1. Loads patient and nurse questionnaire files
2. Cleans and renames variables
3. Scores the 17-item PSNCQQ satisfaction scale
4. Runs descriptive statistics and Cronbach's alpha
5. Runs t-tests, ANOVA, Tukey post hoc tests and multiple linear regression
6. Saves tables and figures

The raw survey data is private and is not included.
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. File paths
# ------------------------------------------------------------
BASE_DIR = Path(__file__).parent
PATIENT_FILE = BASE_DIR / "data" / "patient_questionnaire.xlsx"
NURSE_FILE = BASE_DIR / "data" / "nurse_questionnaire.xlsx"
OUTPUT_DIR = BASE_DIR / "output"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

OUTPUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# 2. Load raw Excel files
# ------------------------------------------------------------
# Patient file: row 1 contains broad grouped headings, row 2 contains real column names.
# So we use header=1, which means Python uses the second row as column names.
patient_raw = pd.read_excel(PATIENT_FILE, header=1)

# Nurse file: real column names are already in the first row.
nurse_raw = pd.read_excel(NURSE_FILE, header=0)

# ------------------------------------------------------------
# 3. Rename columns into short, readable names
# ------------------------------------------------------------
patient_cols = [
    "age_group",
    "gender",
    "marital_status",
    "education",
    "previous_admission",
    "length_of_stay",
    "q1_explanations",
    "q2_instructions",
    "q3_answer_questions",
    "q4_communication",
    "q5_family_informed",
    "q6_family_help",
    "q7_courtesy_respect",
    "q8_checked_on",
    "q9_choices",
    "q10_flexibility",
    "q11_schedule_adjustment",
    "q12_comfort_reassurance",
    "q13_quick_help",
    "q14_medicine_iv_handling",
    "q15_teamwork",
    "q16_peace_quiet",
    "q17_privacy",
    "overall_care_services",
    "overall_health",
    "overall_nursing_care",
    "recommend_hospital",
]

nurse_cols = [
    "nurse_age_group",
    "nurse_language",
    "nurse_education",
    "nurse_experience",
]

patient = patient_raw.copy()
patient.columns = patient_cols

nurse = nurse_raw.copy()
nurse.columns = nurse_cols

# ------------------------------------------------------------
# 4. Clean text values
# ------------------------------------------------------------
def clean_text(x):
    """Convert values to clean strings and keep missing cells as NaN."""
    if pd.isna(x):
        return np.nan
    return " ".join(str(x).strip().split())

for col in patient.columns:
    patient[col] = patient[col].map(clean_text)

for col in nurse.columns:
    nurse[col] = nurse[col].map(clean_text)

# Fix known spelling/spacing inconsistencies found during data inspection.
patient["length_of_stay"] = patient["length_of_stay"].replace({
    "Monthand above": "Month and above"
})

# ------------------------------------------------------------
# 5. Define PSNCQQ satisfaction items and response scoring
# ------------------------------------------------------------
# The main PSNCQQ satisfaction scale contains 17 nursing care items.
psncqq_items = [
    "q1_explanations",
    "q2_instructions",
    "q3_answer_questions",
    "q4_communication",
    "q5_family_informed",
    "q6_family_help",
    "q7_courtesy_respect",
    "q8_checked_on",
    "q9_choices",
    "q10_flexibility",
    "q11_schedule_adjustment",
    "q12_comfort_reassurance",
    "q13_quick_help",
    "q14_medicine_iv_handling",
    "q15_teamwork",
    "q16_peace_quiet",
    "q17_privacy",
]

# The questionnaire scale is Poor, Acceptable, Good, Very Good, Excellent.
likert_map = {
    "Poor": 1,
    "Acceptable": 2,
    "Good": 3,
    "Very Good": 4,
    "Excellent": 5,
}

# Recommendation has an agreement scale.
recommend_map = {
    "Strongly Disagree": 1,
    "Disagree": 2,
    "Agree": 4,
    "Strongly Agree": 5,
}

# Convert PSNCQQ items and general outcome items into numeric scores.
for col in psncqq_items + ["overall_care_services", "overall_health", "overall_nursing_care"]:
    patient[col + "_num"] = patient[col].map(likert_map)

patient["recommend_hospital_num"] = patient["recommend_hospital"].map(recommend_map)

psncqq_num_items = [col + "_num" for col in psncqq_items]

# ------------------------------------------------------------
# 6. Create main satisfaction scores
# ------------------------------------------------------------
# Main outcome: mean score across the 17 PSNCQQ items.
patient["psncqq_mean"] = patient[psncqq_num_items].mean(axis=1)
patient["psncqq_total"] = patient[psncqq_num_items].sum(axis=1)
patient["psncqq_items_answered"] = patient[psncqq_num_items].notna().sum(axis=1)

# Satisfaction category for descriptive reporting.
# These cutoffs are practical descriptive categories for a 1-5 Likert mean.
def satisfaction_category(score):
    if pd.isna(score):
        return np.nan
    if score < 2.5:
        return "Low"
    elif score < 3.5:
        return "Moderate"
    else:
        return "High"

patient["satisfaction_level"] = patient["psncqq_mean"].map(satisfaction_category)
patient["high_satisfaction"] = (patient["psncqq_mean"] >= 3.5).astype(int)

# ------------------------------------------------------------
# 7. Reliability analysis: Cronbach's alpha
# ------------------------------------------------------------
def cronbach_alpha(df):
    """Calculate Cronbach's alpha for a set of questionnaire items."""
    df = df.dropna()
    k = df.shape[1]
    if k <= 1:
        return np.nan
    item_variances = df.var(axis=0, ddof=1)
    total_variance = df.sum(axis=1).var(ddof=1)
    if total_variance == 0:
        return np.nan
    return (k / (k - 1)) * (1 - item_variances.sum() / total_variance)

alpha = cronbach_alpha(patient[psncqq_num_items])

# ------------------------------------------------------------
# 8. Descriptive statistics helpers
# ------------------------------------------------------------
def frequency_table(df, column):
    """Create frequency and percentage table for a categorical variable."""
    counts = df[column].value_counts(dropna=False)
    perc = df[column].value_counts(dropna=False, normalize=True) * 100
    out = pd.DataFrame({
        "Variable": column,
        "Category": counts.index.astype(str),
        "Frequency": counts.values,
        "Percent": perc.round(1).values,
    })
    return out

patient_demo_vars = [
    "age_group",
    "gender",
    "marital_status",
    "education",
    "previous_admission",
    "length_of_stay",
    "overall_health",
]

nurse_demo_vars = [
    "nurse_age_group",
    "nurse_language",
    "nurse_education",
    "nurse_experience",
]

patient_descriptives = pd.concat([frequency_table(patient, col) for col in patient_demo_vars], ignore_index=True)
nurse_descriptives = pd.concat([frequency_table(nurse, col) for col in nurse_demo_vars], ignore_index=True)

satisfaction_summary = pd.DataFrame({
    "Statistic": [
        "N",
        "Mean PSNCQQ score",
        "Standard deviation",
        "Minimum",
        "Maximum",
        "Median",
        "Cronbach alpha",
    ],
    "Value": [
        patient["psncqq_mean"].notna().sum(),
        round(patient["psncqq_mean"].mean(), 3),
        round(patient["psncqq_mean"].std(ddof=1), 3),
        round(patient["psncqq_mean"].min(), 3),
        round(patient["psncqq_mean"].max(), 3),
        round(patient["psncqq_mean"].median(), 3),
        round(alpha, 3),
    ]
})

satisfaction_level_table = frequency_table(patient, "satisfaction_level")

# Item-level means for the 17 items.
item_labels = {
    "q1_explanations": "Q1 Explanations",
    "q2_instructions": "Q2 Instructions",
    "q3_answer_questions": "Q3 Answer questions",
    "q4_communication": "Q4 Communication",
    "q5_family_informed": "Q5 Family informed",
    "q6_family_help": "Q6 Family help",
    "q7_courtesy_respect": "Q7 Courtesy/respect",
    "q8_checked_on": "Q8 Checked on",
    "q9_choices": "Q9 Choices",
    "q10_flexibility": "Q10 Flexibility",
    "q11_schedule_adjustment": "Q11 Schedule adjustment",
    "q12_comfort_reassurance": "Q12 Comfort/reassurance",
    "q13_quick_help": "Q13 Quick help",
    "q14_medicine_iv_handling": "Q14 Medicine/IV handling",
    "q15_teamwork": "Q15 Teamwork",
    "q16_peace_quiet": "Q16 Peace/quiet",
    "q17_privacy": "Q17 Privacy",
}

item_summary_rows = []
for item in psncqq_items:
    numeric = patient[item + "_num"]
    item_summary_rows.append({
        "Item": item_labels[item],
        "N": numeric.notna().sum(),
        "Mean": round(numeric.mean(), 3),
        "SD": round(numeric.std(ddof=1), 3),
        "Poor_n": (patient[item] == "Poor").sum(),
        "Acceptable_n": (patient[item] == "Acceptable").sum(),
        "Good_n": (patient[item] == "Good").sum(),
        "Very_Good_n": (patient[item] == "Very Good").sum(),
        "Excellent_n": (patient[item] == "Excellent").sum(),
    })
item_summary = pd.DataFrame(item_summary_rows)

# ------------------------------------------------------------
# 9. Inferential statistics: t-tests and ANOVA
# ------------------------------------------------------------
# Two-group variables -> Welch independent t-test.
# More-than-two-group variables -> one-way ANOVA, with Tukey post hoc if significant.

def welch_ttest_by_group(df, group_col, outcome_col="psncqq_mean"):
    data = df[[group_col, outcome_col]].dropna()
    groups = [grp[outcome_col].values for _, grp in data.groupby(group_col)]
    labels = list(data.groupby(group_col).groups.keys())
    if len(groups) != 2:
        return None
    t_stat, p_value = stats.ttest_ind(groups[0], groups[1], equal_var=False)
    return {
        "Variable": group_col,
        "Test": "Welch independent t-test",
        "Groups": " vs ".join(map(str, labels)),
        "Statistic": round(t_stat, 4),
        "p_value": round(p_value, 5),
        "Significant_p_lt_0_05": p_value < 0.05,
    }


def anova_by_group(df, group_col, outcome_col="psncqq_mean"):
    data = df[[group_col, outcome_col]].dropna()
    grouped = [(name, grp[outcome_col].values) for name, grp in data.groupby(group_col)]
    groups = [vals for _, vals in grouped if len(vals) > 1]
    labels = [name for name, vals in grouped if len(vals) > 1]
    if len(groups) < 2:
        return None
    f_stat, p_value = stats.f_oneway(*groups)
    return {
        "Variable": group_col,
        "Test": "One-way ANOVA",
        "Groups": ", ".join(map(str, labels)),
        "Statistic": round(f_stat, 4),
        "p_value": round(p_value, 5),
        "Significant_p_lt_0_05": p_value < 0.05,
    }

inferential_results = []
for col in ["gender", "previous_admission"]:
    result = welch_ttest_by_group(patient, col)
    if result:
        inferential_results.append(result)

for col in ["age_group", "marital_status", "education", "length_of_stay", "overall_health"]:
    result = anova_by_group(patient, col)
    if result:
        inferential_results.append(result)

inferential_table = pd.DataFrame(inferential_results)

# Tukey post hoc tests for significant ANOVA results only.
posthoc_tables = {}
for _, row in inferential_table.iterrows():
    if row["Test"] == "One-way ANOVA" and row["Significant_p_lt_0_05"]:
        col = row["Variable"]
        data = patient[[col, "psncqq_mean"]].dropna()
        tukey = pairwise_tukeyhsd(endog=data["psncqq_mean"], groups=data[col], alpha=0.05)
        tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
        posthoc_tables[col] = tukey_df

# ------------------------------------------------------------
# 10. Multiple linear regression
# ------------------------------------------------------------
# This identifies independent predictors of patient satisfaction.
# C() tells statsmodels that the variable is categorical.
model_formula = (
    "psncqq_mean ~ C(age_group) + C(gender) + C(marital_status) + "
    "C(education) + C(previous_admission) + C(length_of_stay) + C(overall_health)"
)

linear_model = smf.ols(model_formula, data=patient).fit()

regression_table = pd.DataFrame({
    "Term": linear_model.params.index,
    "Coefficient": linear_model.params.values,
    "Standard_Error": linear_model.bse.values,
    "t_value": linear_model.tvalues.values,
    "p_value": linear_model.pvalues.values,
    "CI_lower": linear_model.conf_int()[0].values,
    "CI_upper": linear_model.conf_int()[1].values,
}).round(5)

model_summary = pd.DataFrame({
    "Metric": ["N", "R_squared", "Adjusted_R_squared", "F_statistic", "Model_p_value"],
    "Value": [
        int(linear_model.nobs),
        round(linear_model.rsquared, 5),
        round(linear_model.rsquared_adj, 5),
        round(linear_model.fvalue, 5),
        round(linear_model.f_pvalue, 5),
    ]
})

# ------------------------------------------------------------
# 11. Optional Spearman trend correlations for ordered variables
# ------------------------------------------------------------
# These are not the main tests, but are helpful for ordered variables.
age_order = {
    "18-24 years": 1,
    "25-34 years": 2,
    "35-44 years": 3,
    "45-54 years": 4,
    "55 years and above": 5,
}
education_order = {
    "Primary School": 1,
    "High School": 2,
    "diploma": 3,
    "Bachelor": 4,
    "Postgraduate": 5,
}
length_order = {
    "1-3 Days": 1,
    "5-7 Days": 2,
    "10-14 Days": 3,
    "Month and above": 4,
}
health_order = {
    "Poor": 1,
    "Acceptable": 2,
    "Good": 3,
    "Very Good": 4,
    "Excellent": 5,
}

patient["age_ord"] = patient["age_group"].map(age_order)
patient["education_ord"] = patient["education"].map(education_order)
patient["length_of_stay_ord"] = patient["length_of_stay"].map(length_order)
patient["overall_health_ord"] = patient["overall_health"].map(health_order)

spearman_rows = []
for col in ["age_ord", "education_ord", "length_of_stay_ord", "overall_health_ord"]:
    tmp = patient[[col, "psncqq_mean"]].dropna()
    rho, p = stats.spearmanr(tmp[col], tmp["psncqq_mean"])
    spearman_rows.append({
        "Variable": col,
        "Spearman_rho": round(rho, 4),
        "p_value": round(p, 5),
        "N": len(tmp),
        "Significant_p_lt_0_05": p < 0.05,
    })

spearman_table = pd.DataFrame(spearman_rows)

# ------------------------------------------------------------
# 12. Nurse-factor handling note
# ------------------------------------------------------------
nurse_linkage_note = pd.DataFrame({
    "Issue": ["Patient-nurse linkage"],
    "Finding": [
        "The patient and nurse files do not contain a common hospital, ward, nurse ID, patient ID, or other linking variable. "
        "Therefore, nurse age/language/education/experience cannot be validly correlated with individual patient satisfaction in this dataset. "
        "Nurse variables are described separately only."
    ]
})

# ------------------------------------------------------------
# 13. Save cleaned datasets and results workbook
# ------------------------------------------------------------
patient.to_csv(OUTPUT_DIR / "cleaned_patient_data.csv", index=False)
nurse.to_csv(OUTPUT_DIR / "cleaned_nurse_data.csv", index=False)

results_xlsx = OUTPUT_DIR / "analysis_results.xlsx"
with pd.ExcelWriter(results_xlsx, engine="openpyxl") as writer:
    patient_descriptives.to_excel(writer, sheet_name="Patient descriptives", index=False)
    nurse_descriptives.to_excel(writer, sheet_name="Nurse descriptives", index=False)
    satisfaction_summary.to_excel(writer, sheet_name="Satisfaction summary", index=False)
    satisfaction_level_table.to_excel(writer, sheet_name="Satisfaction levels", index=False)
    item_summary.to_excel(writer, sheet_name="PSNCQQ item summary", index=False)
    inferential_table.to_excel(writer, sheet_name="T-tests ANOVA", index=False)
    spearman_table.to_excel(writer, sheet_name="Spearman optional", index=False)
    model_summary.to_excel(writer, sheet_name="Regression summary", index=False)
    regression_table.to_excel(writer, sheet_name="Regression coefficients", index=False)
    nurse_linkage_note.to_excel(writer, sheet_name="Nurse linkage note", index=False)
    for name, df in posthoc_tables.items():
        safe_name = ("Posthoc_" + name)[:31]
        df.to_excel(writer, sheet_name=safe_name, index=False)

# ------------------------------------------------------------
# 14. Create figures
# ------------------------------------------------------------
# Figure 1: Distribution of PSNCQQ mean satisfaction score
plt.figure(figsize=(7, 5))
plt.hist(patient["psncqq_mean"].dropna(), bins=10)
plt.xlabel("Mean PSNCQQ satisfaction score")
plt.ylabel("Number of patients")
plt.title("Distribution of Patient Satisfaction Scores")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_1_psncqq_satisfaction_histogram.png", dpi=200)
plt.close()

# Figure 2: Satisfaction level bar chart
level_order = ["Low", "Moderate", "High"]
level_counts = patient["satisfaction_level"].value_counts().reindex(level_order, fill_value=0)
plt.figure(figsize=(6, 5))
level_counts.plot(kind="bar")
plt.xlabel("Satisfaction level")
plt.ylabel("Number of patients")
plt.title("Patient Satisfaction Level Categories")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_2_satisfaction_level_categories.png", dpi=200)
plt.close()

# Figure 3: Likert stacked bar chart for PSNCQQ items
likert_order = ["Poor", "Acceptable", "Good", "Very Good", "Excellent"]
likert_pct = []
for item in psncqq_items:
    pct = patient[item].value_counts(normalize=True).reindex(likert_order, fill_value=0) * 100
    pct.name = item_labels[item]
    likert_pct.append(pct)
likert_pct_df = pd.DataFrame(likert_pct)
likert_pct_df.to_csv(TABLE_DIR / "psncqq_likert_percentages.csv")

plt.figure(figsize=(10, 9))
left = np.zeros(len(likert_pct_df))
y = np.arange(len(likert_pct_df))
for response in likert_order:
    values = likert_pct_df[response].values
    plt.barh(y, values, left=left, label=response)
    left += values
plt.yticks(y, likert_pct_df.index)
plt.xlabel("Percentage of patients")
plt.title("PSNCQQ Item Responses")
plt.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_3_psncqq_likert_stacked_bar.png", dpi=200, bbox_inches="tight")
plt.close()

# Figure 4: Satisfaction by length of stay boxplot
los_order = ["1-3 Days", "5-7 Days", "10-14 Days", "Month and above"]
los_data = [patient.loc[patient["length_of_stay"] == group, "psncqq_mean"].dropna() for group in los_order]
plt.figure(figsize=(8, 5))
plt.boxplot(los_data, tick_labels=los_order)
plt.xlabel("Length of hospital stay")
plt.ylabel("Mean PSNCQQ score")
plt.title("Patient Satisfaction by Length of Stay")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_4_satisfaction_by_length_of_stay.png", dpi=200)
plt.close()

# Figure 5: Satisfaction by self-rated health boxplot
health_order_plot = ["Poor", "Acceptable", "Good", "Very Good", "Excellent"]
health_data = [patient.loc[patient["overall_health"] == group, "psncqq_mean"].dropna() for group in health_order_plot]
plt.figure(figsize=(8, 5))
plt.boxplot(health_data, tick_labels=health_order_plot)
plt.xlabel("Self-rated health")
plt.ylabel("Mean PSNCQQ score")
plt.title("Patient Satisfaction by Self-Rated Health")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_5_satisfaction_by_self_rated_health.png", dpi=200)
plt.close()

# Figure 6: Regression coefficient plot, excluding intercept.
coef_plot = regression_table[regression_table["Term"] != "Intercept"].copy()
coef_plot = coef_plot.sort_values("Coefficient")
plt.figure(figsize=(9, max(6, 0.35 * len(coef_plot))))
y_pos = np.arange(len(coef_plot))
plt.errorbar(
    coef_plot["Coefficient"],
    y_pos,
    xerr=[coef_plot["Coefficient"] - coef_plot["CI_lower"], coef_plot["CI_upper"] - coef_plot["Coefficient"]],
    fmt="o",
)
plt.axvline(0, linestyle="--")
plt.yticks(y_pos, coef_plot["Term"])
plt.xlabel("Regression coefficient")
plt.title("Predictors of PSNCQQ Satisfaction Score")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_6_regression_coefficients.png", dpi=200)
plt.close()

# Figure 7: Nurse years of experience bar chart
plt.figure(figsize=(7, 5))
nurse["nurse_experience"].value_counts().plot(kind="bar")
plt.xlabel("Years of professional experience")
plt.ylabel("Number of nurses")
plt.title("Nurse Years of Professional Experience")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure_7_nurse_experience.png", dpi=200)
plt.close()

# ------------------------------------------------------------
# 15. Save readable text summary
# ------------------------------------------------------------
summary_txt = OUTPUT_DIR / "analysis_summary.txt"
with open(summary_txt, "w", encoding="utf-8") as f:
    f.write("Nursing Satisfaction Analysis Summary\n")
    f.write("===================================================\n\n")
    f.write(f"Patient sample size: {len(patient)}\n")
    f.write(f"Nurse sample size: {len(nurse)}\n")
    f.write(f"Mean PSNCQQ satisfaction score: {patient['psncqq_mean'].mean():.3f}\n")
    f.write(f"SD PSNCQQ satisfaction score: {patient['psncqq_mean'].std(ddof=1):.3f}\n")
    f.write(f"Cronbach alpha for 17 PSNCQQ items: {alpha:.3f}\n\n")
    f.write("Satisfaction levels:\n")
    f.write(satisfaction_level_table.to_string(index=False))
    f.write("\n\nInferential tests:\n")
    f.write(inferential_table.to_string(index=False))
    f.write("\n\nRegression model summary:\n")
    f.write(model_summary.to_string(index=False))
    f.write("\n\nImportant nurse-factor limitation:\n")
    f.write(nurse_linkage_note.loc[0, "Finding"])

print("Analysis complete")
print(f"Output folder: {OUTPUT_DIR}")
print(satisfaction_summary)
print(inferential_table)
print(model_summary)
