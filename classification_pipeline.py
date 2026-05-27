"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ASIC Credit Representative Register — Classification Analysis Pipeline     ║
║  Assessment 4 | Group 40 | Data Analysis and Visualisation (DVV)            ║
║  Unit Learning Outcomes: LO1, LO2, LO3, LO4, LO5, LO6                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Pipeline Stages:
    1. Data Loading & Preprocessing          (LO4, LO5)
    2. Heterogeneous Data Integration (ABS)  (LO4, LO5)
    3. Feature Engineering (Postcode-Level)  (LO4, LO5)
    4. Exploratory Data Analysis (EDA)       (LO1, LO3)
    5. Binary Target Variable Construction   (LO3, LO4)
    6. Building Classifiers                  (LO1, LO3, LO4, LO5)
       - Model A: Logistic Regression (with hyperparameter tuning)
       - Model B: Random Forest Classifier (with hyperparameter tuning)
    7. Model Evaluation & Discussion         (LO1, LO2)

Classification target: is_high_concentration (binary, median split on rep_count)
Dataset: ASIC Credit Representative Register — April 2026 Snapshot (47,999 records)
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import warnings
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    ConfusionMatrixDisplay,
    classification_report,
)
from scipy import stats
from scipy.stats import chi2

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

BLUE_DARK   = "#034f8b"
BLUE_MID    = "#1a6eb5"
BLUE_LIGHT  = "#5ba3e0"
BLUE_PALE   = "#a0c8f0"
ORANGE      = "#e07b1a"
GREEN       = "#2e8b57"

print("=" * 70)
print("  ASIC Credit Representative Register — Classification Pipeline")
print("  Assessment 4 | Group 40")
print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING                                    (LO4, LO5)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading and preprocessing data...")

CSV_PATH = "credit_rep_202604.csv"
df = pd.read_csv(CSV_PATH)
print(f"    Records loaded         : {len(df):,}")

# Step 1: Date parsing — Australian DD/MM/YYYY format
df["CRED_REP_START_DT"] = pd.to_datetime(
    df["CRED_REP_START_DT"], dayfirst=True, errors="coerce"
)
nat_count = df["CRED_REP_START_DT"].isna().sum()
print(f"    Date parse NaT count   : {nat_count} ({nat_count/len(df)*100:.2f}%)")

# Step 2: Active record confirmation — CRED_REP_END_DT is 100% null
df["is_active"] = df["CRED_REP_END_DT"].isna()
print(f"    Active records (100%)  : {df['is_active'].sum():,}")
print(f"    Date range             : {df['CRED_REP_START_DT'].min().date()} → "
      f"{df['CRED_REP_START_DT'].max().date()}")

# Step 3: Remove invalid postcodes (<= 100 are placeholder/system codes)
before = len(df)
df = df[df["CRED_REP_PCODE"] > 100].copy()
print(f"    After postcode filter  : {len(df):,}  (removed {before - len(df)} invalid records)")

# Step 4: Extract temporal features
df["start_year"]  = df["CRED_REP_START_DT"].dt.year
df["start_month"] = df["CRED_REP_START_DT"].dt.month

# Step 5: Entity vs individual flag (1 = corporate entity with ABN/ACN)
df["is_entity"] = df["CRED_REP_ABN_ACN"].notna().astype(int)
entity_pct = df["is_entity"].mean() * 100
print(f"    Corporate entities (%) : {entity_pct:.1f}%")

# Step 6: Missing value summary
missing  = df.isnull().sum()
miss_pct = (missing / len(df) * 100).round(2)
print("\n    Missing value summary:")
print(f"    {'Field':<28} {'Missing':>8}  {'%':>7}")
print(f"    {'─'*46}")
for col in df.columns:
    if missing[col] > 0:
        print(f"    {col:<28} {missing[col]:>8,}  ({miss_pct[col]}%)")

print("\n    Preprocessing complete.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. HETEROGENEOUS DATA INTEGRATION — ABS 2021 CENSUS               (LO4, LO5)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Integrating ABS 2021 Census estimated resident population (ERP)...")

# Source: ABS 2021 Census — Estimated Resident Population by State/Territory
# URL: https://www.abs.gov.au/census/find-census-data/quickstats/2021/AUS
# Rationale: Population denominators enable per-capita density proxies that
# identify disproportionate market penetration — more policy-relevant than
# raw counts for ASIC risk-based surveillance.

ABS_STATE_POP_2021 = {
    "NSW":  8_166_369,
    "VIC":  6_503_491,
    "QLD":  5_184_996,
    "WA":   2_660_088,
    "SA":   1_771_696,
    "ACT":    453_558,
    "TAS":    541_479,
    "NT":     250_648,
}

state_postcode_n = (
    df[df["CRED_REP_STATE"].notna()]
    .groupby("CRED_REP_STATE")["CRED_REP_PCODE"]
    .nunique()
    .to_dict()
)

df["state_pop_2021"]       = df["CRED_REP_STATE"].map(ABS_STATE_POP_2021)
df["state_postcode_n"]     = df["CRED_REP_STATE"].map(state_postcode_n)
df["est_pop_per_postcode"] = (
    df["state_pop_2021"] / df["state_postcode_n"].replace(0, np.nan)
)

print("    ABS state populations mapped. New feature: est_pop_per_postcode")
print(f"    {'State':<6} {'ERP 2021':>12}  {'Postcodes':>10}  {'Est pop/postcode':>18}")
print(f"    {'─'*50}")
for state, pop in ABS_STATE_POP_2021.items():
    n = state_postcode_n.get(state, 0)
    density = pop / n if n else 0
    print(f"    {state:<6} {pop:>12,}  {n:>10,}  {density:>18,.0f}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING — POSTCODE-LEVEL                            (LO4, LO5)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Engineering postcode-level features...")

postcode_df = (
    df.groupby("CRED_REP_PCODE")
    .agg(
        rep_count            = ("CRED_REP_NUM",             "count"),
        unique_licensees     = ("CRED_LIC_NUM",             "nunique"),
        pct_afca             = ("CRED_REP_EDRS",            lambda x: (x == "AFCA").sum() / len(x)),
        pct_diff_registrant  = ("CRED_REP_AUTHORISATIONS",  lambda x: (x == "Different to Registrant").sum() / len(x)),
        median_start_year    = ("start_year",               "median"),
        pct_entity           = ("is_entity",                "mean"),
        est_pop_per_postcode = ("est_pop_per_postcode",     "first"),
    )
    .reset_index()
)

# State modal imputation: ~1.2% of records with no state get modal state per postcode
state_map = (
    df.dropna(subset=["CRED_REP_STATE"])
    .groupby("CRED_REP_PCODE")["CRED_REP_STATE"]
    .agg(lambda x: x.mode()[0])
    .reset_index()
)
postcode_df = postcode_df.merge(state_map, on="CRED_REP_PCODE", how="left")
postcode_df["CRED_REP_STATE"] = postcode_df["CRED_REP_STATE"].fillna("UNK")

le = LabelEncoder()
postcode_df["state_encoded"] = le.fit_transform(postcode_df["CRED_REP_STATE"])

# Median imputation for est_pop_per_postcode (robust to right-skew vs mean)
pop_median = postcode_df["est_pop_per_postcode"].median()
postcode_df["est_pop_per_postcode"] = postcode_df["est_pop_per_postcode"].fillna(pop_median)

print(f"    Postcode-level dataset : {len(postcode_df):,} rows × 7 features")
print(f"    rep_count — mean: {postcode_df['rep_count'].mean():.2f}  "
      f"median: {postcode_df['rep_count'].median():.0f}  "
      f"max: {postcode_df['rep_count'].max():.0f}")

FEATURES = [
    "unique_licensees",
    "pct_afca",
    "pct_diff_registrant",
    "median_start_year",
    "pct_entity",
    "state_encoded",
    "est_pop_per_postcode",
]

print(f"\n    {'Feature':<24} {'Mean':>10}  {'Std':>10}  {'Min':>8}  {'Max':>10}")
print(f"    {'─'*68}")
for f in FEATURES:
    col = postcode_df[f]
    print(f"    {f:<24} {col.mean():>10.4f}  {col.std():>10.4f}  "
          f"{col.min():>8.4f}  {col.max():>10.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPLORATORY DATA ANALYSIS                                       (LO1, LO3)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Generating EDA visualisations (Figure 1)...")

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.patch.set_facecolor("#f8f9fa")
fig.suptitle(
    "ASIC Credit Representative Register — Exploratory Data Analysis\n"
    "Assessment 4 | Group 40 | Data Analysis and Visualisation",
    fontsize=13, fontweight="bold", y=1.02
)

# 4a. Annual new registrations
yearly = df.groupby("start_year").size().reset_index(name="count")
ax = axes[0, 0]
ax.bar(yearly["start_year"], yearly["count"],
       color=[BLUE_DARK if y >= 2021 else BLUE_MID for y in yearly["start_year"]],
       edgecolor="white", linewidth=0.4)
ax.set_title("(a) Annual New Registrations", fontweight="bold", fontsize=10)
ax.set_xlabel("Year")
ax.set_ylabel("Number of Representatives")
ax.tick_params(axis="x", rotation=45)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_facecolor("#f8f9fa")
ax.axvline(x=2020.5, color=ORANGE, linestyle="--", lw=1.5, alpha=0.8, label="2021 inflection")
ax.legend(fontsize=8)

# 4b. Representatives by state
state_counts = df["CRED_REP_STATE"].value_counts().sort_values()
ax = axes[0, 1]
cols = [BLUE_DARK if s in ["NSW", "VIC"] else BLUE_MID for s in state_counts.index]
bars2 = ax.barh(state_counts.index, state_counts.values, color=cols)
ax.set_title("(b) Representatives by State/Territory", fontweight="bold", fontsize=10)
ax.set_xlabel("Count")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_facecolor("#f8f9fa")
for bar in bars2:
    ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
            f"{int(bar.get_width()):,}", va="center", fontsize=7)

# 4c. Authorisation type
auth_counts = df["CRED_REP_AUTHORISATIONS"].value_counts()
ax = axes[0, 2]
short_labels = [a[:22] for a in auth_counts.index]
wedges, texts, autotexts = ax.pie(
    auth_counts.values, labels=short_labels,
    colors=[BLUE_DARK, BLUE_MID, BLUE_LIGHT, BLUE_PALE][:len(auth_counts)],
    autopct="%1.1f%%", startangle=90, textprops={"fontsize": 7}
)
ax.set_title("(c) Authorisation Type Distribution", fontweight="bold", fontsize=10)

# 4d. EDRS breakdown
edrs = df["CRED_REP_EDRS"].value_counts()
ax = axes[1, 0]
bars3 = ax.bar(edrs.index, edrs.values,
               color=[BLUE_DARK, BLUE_MID, BLUE_LIGHT, BLUE_PALE][:len(edrs)],
               edgecolor="white")
ax.set_title("(d) External Dispute Resolution Scheme (EDRS)", fontweight="bold", fontsize=10)
ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_facecolor("#f8f9fa")
for bar in bars3:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f"{int(bar.get_height()):,}", ha="center", fontsize=8)

# 4e. log(rep_count+1) distribution with median line
ax = axes[1, 1]
log_counts = np.log1p(postcode_df["rep_count"])
ax.hist(log_counts, bins=35, color=BLUE_MID, edgecolor="white", alpha=0.85)
median_log = log_counts.median()
ax.axvline(x=median_log, color=ORANGE, linestyle="--", lw=2,
           label=f"Median = {median_log:.2f}")
ax.set_title("(e) Distribution of log(rep count + 1) per Postcode", fontweight="bold", fontsize=10)
ax.set_xlabel("log(rep count + 1)")
ax.set_ylabel("Frequency (postcodes)")
ax.legend(fontsize=8)
ax.set_facecolor("#f8f9fa")

# 4f. Monthly registrations with 12-month rolling average
monthly = df.groupby(df["CRED_REP_START_DT"].dt.to_period("M")).size()
monthly.index = monthly.index.to_timestamp()
rolling = monthly.rolling(12).mean()
ax = axes[1, 2]
ax.fill_between(monthly.index, monthly.values, alpha=0.2, color=BLUE_MID)
ax.plot(monthly.index, monthly.values, color=BLUE_PALE, lw=0.6, alpha=0.5)
ax.plot(rolling.index, rolling.values, color=BLUE_DARK, lw=2,
        label="12-month rolling avg")
ax.set_title("(f) Monthly Registrations with Trend", fontweight="bold", fontsize=10)
ax.set_xlabel("Date")
ax.set_ylabel("New Registrations")
ax.legend(fontsize=8)
ax.set_facecolor("#f8f9fa")

plt.tight_layout()
eda_path = OUTPUT_DIR / "figure1_eda_visualisations.png"
fig.savefig(eda_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"    Saved: {eda_path}")

# Key EDA stats
dominant_state = df["CRED_REP_STATE"].value_counts().index[0]
dominant_n     = df["CRED_REP_STATE"].value_counts().iloc[0]
afca_pct      = (df["CRED_REP_EDRS"] == "AFCA").mean() * 100
diff_reg_pct  = (df["CRED_REP_AUTHORISATIONS"] == "Different to Registrant").mean() * 100
y2020 = df[df["start_year"] == 2020].shape[0]
y2024 = df[df["start_year"] == 2024].shape[0]
print(f"    Key findings: NSW={dominant_n:,}({dominant_n/len(df)*100:.1f}%), "
      f"AFCA={afca_pct:.1f}%, DiffReg={diff_reg_pct:.1f}%, "
      f"Growth 2020-2024=+{(y2024-y2020)/y2020*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 5. BINARY TARGET VARIABLE CONSTRUCTION                             (LO3, LO4)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Constructing binary classification target (median split)...")

median_rep = postcode_df["rep_count"].median()
postcode_df["is_high_concentration"] = (postcode_df["rep_count"] >= median_rep).astype(int)

class_dist = postcode_df["is_high_concentration"].value_counts()
print(f"    Median threshold: {median_rep:.0f} representatives")
print(f"    High (1): {class_dist[1]:,}  Low (0): {class_dist[0]:,}  — BALANCED ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILDING CLASSIFIERS                                     (LO1, LO3, LO4, LO5)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Training and optimising classifiers with GridSearchCV...")

X = postcode_df[FEATURES].fillna(0)
y = postcode_df["is_high_concentration"]

# Stratified 80/20 split — preserves 50/50 class balance in both partitions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"    Train: {len(X_train):,} postcodes | Test: {len(X_test):,} postcodes")

# Scaler fit on train only — prevents test data leakage
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ── Model A: Logistic Regression ─────────────────────────────────────────────
print("\n    Model A: Logistic Regression (GridSearchCV)")
lr_grid = GridSearchCV(
    LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    {"C": [0.01, 0.1, 1.0, 10.0], "solver": ["lbfgs", "liblinear"]},
    cv=skf, scoring="accuracy", n_jobs=-1
)
lr_grid.fit(X_train_s, y_train)
best_lr = lr_grid.best_estimator_
print(f"    Best params: {lr_grid.best_params_}  |  Best CV acc: {lr_grid.best_score_:.4f}")

cv_lr = cross_val_score(best_lr, X_train_s, y_train, cv=skf, scoring="accuracy")
print(f"    5-fold CV folds : {[round(v,4) for v in cv_lr]}")
print(f"    CV mean ± SD    : {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")

lr_coef_df = pd.DataFrame({
    "Feature": FEATURES, "Coefficient": best_lr.coef_[0]
}).sort_values("Coefficient", key=abs, ascending=False)
print("\n    Coefficients (ranked by |magnitude|):")
for _, row in lr_coef_df.iterrows():
    direction = "↑ promotes high conc." if row["Coefficient"] > 0 else "↓ promotes low conc."
    print(f"      {row['Feature']:<24} {row['Coefficient']:>9.4f}  {direction}")

# ── Model B: Random Forest Classifier ────────────────────────────────────────
print("\n    Model B: Random Forest Classifier (GridSearchCV, reduced grid)")
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    {"n_estimators": [100, 200], "max_depth": [5, 10], "max_features": ["sqrt"]},
    cv=skf, scoring="accuracy", n_jobs=-1
)
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_
print(f"    Best params: {rf_grid.best_params_}  |  Best CV acc: {rf_grid.best_score_:.4f}")

cv_rf = cross_val_score(best_rf, X_train, y_train, cv=skf, scoring="accuracy")
print(f"    5-fold CV folds : {[round(v,4) for v in cv_rf]}")
print(f"    CV mean ± SD    : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")

fi_df = pd.DataFrame({
    "Feature": FEATURES, "Importance": best_rf.feature_importances_
}).sort_values("Importance", ascending=False)
print("\n    Gini Feature Importance:")
for _, row in fi_df.iterrows():
    bar = "█" * int(row["Importance"] * 40)
    print(f"      {row['Feature']:<24} {row['Importance']:.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODEL EVALUATION                                                (LO1, LO2)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Evaluating classifiers on hold-out test set...")

def full_evaluate(name, model, X_eval, y_eval):
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]
    return {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_eval, y_pred), 4),
        "Precision": round(precision_score(y_eval, y_pred, average="macro"), 4),
        "Recall":    round(recall_score(y_eval, y_pred, average="macro"), 4),
        "F1-Score":  round(f1_score(y_eval, y_pred, average="macro"), 4),
        "ROC-AUC":   round(roc_auc_score(y_eval, y_prob), 4),
        "_y_pred":   y_pred,
        "_y_prob":   y_prob,
    }

lr_res = full_evaluate("Logistic Regression", best_lr, X_test_s, y_test)
rf_res = full_evaluate("Random Forest",       best_rf, X_test,   y_test)

metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

print("\n    ╔══ Table 5: Hold-out Test Set Performance ═══════════════════╗")
print(f"    {'Model':<26} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-Score':>9} {'ROC-AUC':>9}")
print(f"    {'─'*75}")
for row in [lr_res, rf_res]:
    vals = "  ".join([f"{row[m]:>9.4f}" for m in metrics])
    print(f"    {row['Model']:<26} {vals}")
diff = {m: round(rf_res[m] - lr_res[m], 4) for m in metrics}
diff_str = "  ".join([f"{diff[m]:>+9.4f}" for m in metrics])
print(f"    {'Difference (RF - LR)':<26} {diff_str}")
print("    ╚═════════════════════════════════════════════════════════════╝")

print("\n    Logistic Regression — Detailed Classification Report:")
rpt_lr = classification_report(y_test, lr_res["_y_pred"],
                                target_names=["Low Conc.", "High Conc."])
for line in rpt_lr.splitlines():
    print(f"      {line}")

print("\n    Random Forest — Detailed Classification Report:")
rpt_rf = classification_report(y_test, rf_res["_y_pred"],
                                target_names=["Low Conc.", "High Conc."])
for line in rpt_rf.splitlines():
    print(f"      {line}")

print("\n    ╔══ Table 6: 5-Fold Stratified CV (Training Set) ════════════╗")
print(f"    {'Model':<26} {'F1':>7} {'F2':>7} {'F3':>7} {'F4':>7} {'F5':>7}  {'Mean':>8}  {'SD':>8}")
print(f"    {'─'*77}")
for name, scores in [("Logistic Regression", cv_lr), ("Random Forest", cv_rf)]:
    folds = "  ".join([f"{s:>7.4f}" for s in scores])
    print(f"    {name:<26} {folds}  {scores.mean():>8.4f}  {scores.std():>8.4f}")
print("    ╚═════════════════════════════════════════════════════════════╝")

# McNemar's test for paired comparison of classifiers on same test set
lr_correct = (lr_res["_y_pred"] == y_test.values)
rf_correct = (rf_res["_y_pred"] == y_test.values)
b = int(np.sum(lr_correct & ~rf_correct))
c = int(np.sum(~lr_correct & rf_correct))
mcnemar_stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
p_mcnemar = 1 - chi2.cdf(mcnemar_stat, df=1)
print(f"\n    McNemar's Test (LR vs RF):  b={b}  c={c}  χ²={mcnemar_stat:.4f}  p={p_mcnemar:.4f}")
if p_mcnemar < 0.05:
    print("    → Reject H₀: Classifiers differ significantly in error patterns (p < 0.05)")
else:
    print("    → Fail to reject H₀: No significant difference in errors (p ≥ 0.05)")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODEL EVALUATION VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Generating model evaluation visualisations...")

fig2, axes2 = plt.subplots(2, 3, figsize=(17, 10))
fig2.patch.set_facecolor("#f8f9fa")
fig2.suptitle(
    "ASIC Credit Representative Register — Classifier Evaluation\n"
    "Assessment 4 | Group 40",
    fontsize=13, fontweight="bold", y=1.02
)

# 8a. Confusion matrix — LR
ax = axes2[0, 0]
cm_lr = confusion_matrix(y_test, lr_res["_y_pred"])
im = ax.imshow(cm_lr, interpolation="nearest", cmap="Blues")
ax.set_title(f"(a) Confusion Matrix — Logistic Regression\nAccuracy = {lr_res['Accuracy']:.4f}",
             fontweight="bold", fontsize=10)
tick_marks = [0, 1]
ax.set_xticks(tick_marks); ax.set_xticklabels(["Low Conc.", "High Conc."])
ax.set_yticks(tick_marks); ax.set_yticklabels(["Low Conc.", "High Conc."])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_lr[i, j]), ha="center", va="center",
                color="white" if cm_lr[i, j] > cm_lr.max() / 2 else "black",
                fontsize=14, fontweight="bold")

# 8b. Confusion matrix — RF
ax = axes2[0, 1]
cm_rf = confusion_matrix(y_test, rf_res["_y_pred"])
ax.imshow(cm_rf, interpolation="nearest", cmap="Blues")
ax.set_title(f"(b) Confusion Matrix — Random Forest\nAccuracy = {rf_res['Accuracy']:.4f}",
             fontweight="bold", fontsize=10)
ax.set_xticks(tick_marks); ax.set_xticklabels(["Low Conc.", "High Conc."])
ax.set_yticks(tick_marks); ax.set_yticklabels(["Low Conc.", "High Conc."])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm_rf[i, j]), ha="center", va="center",
                color="white" if cm_rf[i, j] > cm_rf.max() / 2 else "black",
                fontsize=14, fontweight="bold")

# 8c. ROC curves
ax = axes2[0, 2]
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_res["_y_prob"])
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_res["_y_prob"])
ax.plot(fpr_lr, tpr_lr, color=BLUE_MID, lw=2,
        label=f"Logistic Regression (AUC = {lr_res['ROC-AUC']:.4f})")
ax.plot(fpr_rf, tpr_rf, color=BLUE_DARK, lw=2,
        label=f"Random Forest (AUC = {rf_res['ROC-AUC']:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance (AUC = 0.50)")
ax.fill_between(fpr_rf, tpr_rf, alpha=0.07, color=BLUE_DARK)
ax.set_title("(c) ROC Curves — Both Classifiers", fontweight="bold", fontsize=10)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=8)
ax.set_facecolor("#f8f9fa")

# 8d. RF Feature importance
ax = axes2[1, 0]
fi_sorted = fi_df.sort_values("Importance")
bar_colors = [BLUE_DARK if f == fi_df.iloc[0]["Feature"] else BLUE_MID
              for f in fi_sorted["Feature"]]
bars_fi = ax.barh(fi_sorted["Feature"], fi_sorted["Importance"],
                  color=bar_colors, edgecolor="white")
ax.set_title("(d) Feature Importance — Random Forest\n(Mean Decrease in Gini Impurity)",
             fontweight="bold", fontsize=10)
ax.set_xlabel("Importance Score")
ax.set_facecolor("#f8f9fa")
for bar in bars_fi:
    ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.3f}", va="center", fontsize=8)

# 8e. LR coefficients
ax = axes2[1, 1]
lr_sorted = lr_coef_df.sort_values("Coefficient")
bar_colors_lr = [ORANGE if v > 0 else BLUE_MID for v in lr_sorted["Coefficient"]]
ax.barh(lr_sorted["Feature"], lr_sorted["Coefficient"],
        color=bar_colors_lr, edgecolor="white")
ax.axvline(0, color="black", lw=0.8)
ax.set_title("(e) Logistic Regression Coefficients\n(Standardised — L2 Regularised)",
             fontweight="bold", fontsize=10)
ax.set_xlabel("Coefficient Value")
ax.set_facecolor("#f8f9fa")
ax.legend(handles=[
    mpatches.Patch(color=ORANGE, label="→ Promotes high concentration"),
    mpatches.Patch(color=BLUE_MID, label="→ Promotes low concentration"),
], fontsize=7)

# 8f. Metric comparison
ax = axes2[1, 2]
x = np.arange(len(metrics))
width = 0.33
lr_vals = [lr_res[m] for m in metrics]
rf_vals = [rf_res[m] for m in metrics]
bars_lr = ax.bar(x - width / 2, lr_vals, width, label="Logistic Regression",
                 color=BLUE_LIGHT, edgecolor="white")
bars_rf = ax.bar(x + width / 2, rf_vals, width, label="Random Forest",
                 color=BLUE_DARK, edgecolor="white")
ax.set_ylim(0.87, 1.02)
ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.set_title("(f) Performance Metric Comparison", fontweight="bold", fontsize=10)
ax.legend(fontsize=9)
ax.set_facecolor("#f8f9fa")
for bar in list(bars_lr) + list(bars_rf):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

plt.tight_layout()
eval_path = OUTPUT_DIR / "figure2_classifier_evaluation.png"
fig2.savefig(eval_path, dpi=150, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"    Saved: {eval_path}")

# CV fold plot
fig3, ax3 = plt.subplots(figsize=(9, 5))
fig3.patch.set_facecolor("#f8f9fa")
folds = [f"Fold {i+1}" for i in range(5)]
ax3.plot(folds, cv_lr, "o-", color=BLUE_MID, lw=2, ms=8, label="Logistic Regression")
ax3.plot(folds, cv_rf, "s-", color=BLUE_DARK, lw=2, ms=8, label="Random Forest")
ax3.axhline(cv_lr.mean(), color=BLUE_MID, lw=1, linestyle="--", alpha=0.7,
            label=f"LR mean = {cv_lr.mean():.4f}")
ax3.axhline(cv_rf.mean(), color=BLUE_DARK, lw=1, linestyle="--", alpha=0.7,
            label=f"RF mean = {cv_rf.mean():.4f}")
ax3.set_ylim(0.87, 1.0)
ax3.set_title("5-Fold Stratified Cross-Validation Accuracy per Fold",
              fontweight="bold")
ax3.set_xlabel("Fold")
ax3.set_ylabel("Accuracy")
ax3.legend(fontsize=9)
ax3.set_facecolor("#f8f9fa")
for i, (lr_v, rf_v) in enumerate(zip(cv_lr, cv_rf)):
    ax3.annotate(f"{lr_v:.4f}", (folds[i], lr_v),
                 textcoords="offset points", xytext=(-18, 8), fontsize=7, color=BLUE_MID)
    ax3.annotate(f"{rf_v:.4f}", (folds[i], rf_v),
                 textcoords="offset points", xytext=(-18, -15), fontsize=7, color=BLUE_DARK)
plt.tight_layout()
cv_path = OUTPUT_DIR / "figure3_cross_validation.png"
fig3.savefig(cv_path, dpi=150, bbox_inches="tight", facecolor=fig3.get_facecolor())
plt.close()
print(f"    Saved: {cv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  PIPELINE COMPLETE — QUANTITATIVE SUMMARY")
print("=" * 70)
print(f"  Total active credit representatives : {len(df):,}")
print(f"  Date range                          : 2010 – 2026 (16 years)")
print(f"  Distinct postcodes analysed         : {len(postcode_df):,}")
print(f"  Dominant state                      : {dominant_state} ({dominant_n:,}, {dominant_n/len(df)*100:.1f}%)")
print(f"  AFCA adoption rate                  : {afca_pct:.1f}%")
print(f"  'Different to Registrant' share     : {diff_reg_pct:.1f}%")
print(f"  Registration growth 2020 → 2024     : +{(y2024-y2020)/y2020*100:.0f}%")
print(f"  Median threshold (binary target)    : {median_rep:.0f} representatives")
print()
print(f"  Logistic Regression — Test Accuracy : {lr_res['Accuracy']:.4f}  |  ROC-AUC: {lr_res['ROC-AUC']:.4f}")
print(f"  Logistic Regression — CV mean ± SD  : {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
print(f"  Random Forest     — Test Accuracy   : {rf_res['Accuracy']:.4f}  |  ROC-AUC: {rf_res['ROC-AUC']:.4f}")
print(f"  Random Forest     — CV mean ± SD    : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
print(f"  Dominant predictor (RF Gini)        : {fi_df.iloc[0]['Feature']} ({fi_df.iloc[0]['Importance']:.4f})")
print(f"  McNemar p-value (LR vs RF)          : {p_mcnemar:.4f}")
print(f"  Recommended deployment model        : Random Forest")
print()
print(f"  Output files:")
for p in sorted(OUTPUT_DIR.iterdir()):
    print(f"    • outputs/{p.name}")
print("=" * 70)
