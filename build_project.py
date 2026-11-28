from pathlib import Path
import json
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# ============================================================
# 1. PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
IMAGES_DIR = BASE_DIR / "images"
MODELS_DIR = BASE_DIR / "models"

for directory in [PROCESSED_DIR, IMAGES_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

POSTINGS_FILE = RAW_DIR / "job_postings.csv"
SKILLS_FILE = RAW_DIR / "job_skills.csv"
SUMMARY_FILE = RAW_DIR / "job_summary.csv"

CLEANED_FILE = PROCESSED_DIR / "cleaned_dataset.csv"
MODEL_DATA_FILE = PROCESSED_DIR / "model_dataset.csv"
MODEL_RESULTS_FILE = BASE_DIR / "model_results.csv"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
LR_MODEL_FILE = MODELS_DIR / "logistic_regression.pkl"
DT_MODEL_FILE = MODELS_DIR / "decision_tree.pkl"

print("=" * 68)
print("DATA CAREER INTELLIGENCE — VERIFIED BUILD PIPELINE")
print("=" * 68)

# ============================================================
# 2. VERIFY INPUT FILES
# ============================================================
for file_path in [POSTINGS_FILE, SKILLS_FILE, SUMMARY_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required input file: {file_path}")

# ============================================================
# 3. LOAD + INTEGRATE DATA
# ============================================================
print("\n[1/10] Loading the three raw Kaggle CSV files...")
postings = pd.read_csv(POSTINGS_FILE)
skills = pd.read_csv(SKILLS_FILE)
summary = pd.read_csv(SUMMARY_FILE)

print("  job_postings:", postings.shape)
print("  job_skills:  ", skills.shape)
print("  job_summary: ", summary.shape)

required_postings = {"job_link", "job_title", "company", "job_location", "search_country"}
required_skills = {"job_link", "job_skills"}
required_summary = {"job_link", "job_summary"}
for name, frame, required in [
    ("job_postings", postings, required_postings),
    ("job_skills", skills, required_skills),
    ("job_summary", summary, required_summary),
]:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing expected columns: {sorted(missing)}")

print("\n[2/10] Merging on job_link...")
df = postings.merge(skills, on="job_link", how="inner", validate="one_to_one")
df = df.merge(summary, on="job_link", how="inner", validate="one_to_one")
print("  merged shape:", df.shape)

# ============================================================
# 4. QUALITY ASSESSMENT
# ============================================================
print("\n[3/10] Quality assessment...")
quality = {
    "raw_rows": int(len(df)),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "duplicate_job_links": int(df["job_link"].duplicated().sum()),
    "duplicate_summaries": int(df["job_summary"].duplicated().sum()),
    "missing_job_title": int(df["job_title"].isna().sum()),
    "missing_job_skills": int(df["job_skills"].isna().sum()),
    "missing_job_summary": int(df["job_summary"].isna().sum()),
}
print(json.dumps(quality, indent=2))

# ============================================================
# 5. CLEANING + ROLE NORMALIZATION
# ============================================================
print("\n[4/10] Cleaning data and normalizing target roles...")
clean = df.copy()
clean["job_title"] = clean["job_title"].fillna("").astype(str).str.strip()
clean["job_summary"] = clean["job_summary"].fillna("").astype(str)
clean["job_skills"] = clean["job_skills"].fillna("").astype(str)

# Remove exact duplicate job descriptions to reduce reposting bias / leakage.
clean["summary_normalized"] = (
    clean["job_summary"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)
clean = clean.drop_duplicates(subset=["summary_normalized"]).copy()

# Remove clearly uninformative summaries.
clean["summary_length"] = clean["job_summary"].str.len()
clean = clean[clean["summary_length"] >= 200].copy()

# Conservative target-role mapping: only titles that explicitly contain the target role.
def classify_role(title: str) -> str:
    t = re.sub(r"\s+", " ", str(title).lower().strip())
    if re.search(r"\b(machine learning|ml)\s+engineer\b", t):
        return "Machine Learning Engineer"
    if re.search(r"\bdata\s+scientist\b", t):
        return "Data Scientist"
    if re.search(r"\bdata\s+engineer\b", t):
        return "Data Engineer"
    if re.search(r"\bdata\s+analyst\b", t):
        return "Data Analyst"
    return "Other"

clean["target_role"] = clean["job_title"].apply(classify_role)
role_counts_before = clean["target_role"].value_counts()
clean = clean[clean["target_role"] != "Other"].copy()

print("  role mapping before removing Other:")
print(role_counts_before.to_string())
print("\n  retained target-role rows:")
print(clean["target_role"].value_counts().to_string())

# ============================================================
# 6. SKILL ENGINEERING
# ============================================================
print("\n[5/10] Normalizing and engineering technical-skill features...")

# 40 canonical technical skills. Alias matching is done against comma-separated extracted skills.
SKILL_ALIASES = {
    "python": ["python"],
    "sql": ["sql"],
    "r": ["r", "r programming"],
    "excel": ["excel", "microsoft excel"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "looker": ["looker"],
    "java": ["java"],
    "scala": ["scala"],
    "c++": ["c++", "cpp"],
    "javascript": ["javascript", "js"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "spark": ["spark", "apache spark", "pyspark"],
    "hadoop": ["hadoop", "apache hadoop"],
    "snowflake": ["snowflake"],
    "databricks": ["databricks"],
    "redshift": ["redshift", "aws redshift"],
    "bigquery": ["bigquery", "google bigquery"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo db"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "scikit-learn": ["scikit-learn", "scikit learn", "scikitlearn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "py torch"],
    "keras": ["keras"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "statistics": ["statistics", "statistical analysis", "statistical modeling"],
    "data visualization": ["data visualization", "data visualisation"],
    "git": ["git"],
    "github": ["github"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "kafka": ["kafka", "apache kafka"],
}
SKILL_COLUMNS = list(SKILL_ALIASES.keys())


def split_skill_tokens(skill_string: str):
    return [
        re.sub(r"\s+", " ", token.lower().strip())
        for token in str(skill_string).split(",")
        if token.strip()
    ]


def has_skill(skill_string: str, aliases):
    tokens = split_skill_tokens(skill_string)
    for token in tokens:
        for alias in aliases:
            # Exact match or alias appearing as a meaningful phrase inside one extracted skill token.
            if token == alias or alias in token:
                # Protect single-letter R from false substring matches.
                if alias == "r" and token not in {"r", "r programming"}:
                    continue
                return 1
    return 0

for canonical, aliases in SKILL_ALIASES.items():
    clean[canonical] = clean["job_skills"].apply(lambda x: has_skill(x, aliases))

clean["technical_skill_count"] = clean[SKILL_COLUMNS].sum(axis=1)
clean.to_csv(CLEANED_FILE, index=False)

model_data = clean[["job_link", "job_title", "target_role"] + SKILL_COLUMNS].copy()
model_data.to_csv(MODEL_DATA_FILE, index=False)
print("  cleaned dataset:", CLEANED_FILE)
print("  model dataset:  ", MODEL_DATA_FILE)

# ============================================================
# 7. EDA — 8 CHARTS
# ============================================================
print("\n[6/10] Creating EDA charts...")

# 1) Role distribution
role_counts = clean["target_role"].value_counts()
plt.figure(figsize=(9, 5))
plt.bar(role_counts.index, role_counts.values)
plt.title("Distribution of Target Job Roles")
plt.xlabel("Role"); plt.ylabel("Job postings"); plt.xticks(rotation=15)
plt.tight_layout(); plt.savefig(IMAGES_DIR / "01_role_distribution.png", dpi=160); plt.close()

# 2) Top overall skills
overall_demand = (clean[SKILL_COLUMNS].mean() * 100).sort_values(ascending=False)
top15 = overall_demand.head(15)
plt.figure(figsize=(10, 7))
plt.barh(top15.index, top15.values)
plt.title("Top 15 Technical Skills Across Target Roles")
plt.xlabel("Share of job postings (%)"); plt.ylabel("Skill")
plt.tight_layout(); plt.savefig(IMAGES_DIR / "02_top_skills_overall.png", dpi=160); plt.close()

# 3) Role-skill heatmap
role_skill = clean.groupby("target_role")[SKILL_COLUMNS].mean() * 100
heat_skills = overall_demand.head(15).index.tolist()
heat = role_skill[heat_skills]
fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(heat.values, aspect="auto")
ax.set_xticks(range(len(heat.columns))); ax.set_xticklabels(heat.columns, rotation=45, ha="right")
ax.set_yticks(range(len(heat.index))); ax.set_yticklabels(heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        ax.text(j, i, f"{heat.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="Demand (%)")
ax.set_title("Skill Demand by Role (%)")
ax.set_xlabel("Skill"); ax.set_ylabel("Role")
plt.tight_layout(); plt.savefig(IMAGES_DIR / "03_skill_heatmap_by_role.png", dpi=160); plt.close()

# 4) Number of selected technical skills per posting
plt.figure(figsize=(9, 5))
plt.hist(clean["technical_skill_count"], bins=range(0, int(clean["technical_skill_count"].max()) + 2), align="left", rwidth=0.9)
plt.title("Distribution of Selected Technical Skills per Job")
plt.xlabel("Number of selected technical skills"); plt.ylabel("Job postings")
plt.tight_layout(); plt.savefig(IMAGES_DIR / "04_skill_count_distribution.png", dpi=160); plt.close()

# 5-8) Top skills for each role
role_file_names = {
    "Data Analyst": "05_data_analyst_top_skills.png",
    "Data Scientist": "06_data_scientist_top_skills.png",
    "Data Engineer": "07_data_engineer_top_skills.png",
    "Machine Learning Engineer": "08_ml_engineer_top_skills.png",
}
for role, filename in role_file_names.items():
    values = (clean.loc[clean["target_role"] == role, SKILL_COLUMNS].mean() * 100).sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 6))
    plt.barh(values.index, values.values)
    plt.title(f"Top Technical Skills — {role}")
    plt.xlabel("Share of role postings (%)"); plt.ylabel("Skill")
    plt.tight_layout(); plt.savefig(IMAGES_DIR / filename, dpi=160); plt.close()

# ============================================================
# 8. MACHINE LEARNING
# ============================================================
print("\n[7/10] Training Logistic Regression and Decision Tree...")
X = clean[SKILL_COLUMNS]
y = clean["target_role"]

if y.value_counts().min() < 2:
    raise ValueError("At least one target role has fewer than 2 rows; cannot stratify train/test split.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

lr = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
dt = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)

# ============================================================
# 9. EVALUATION
# ============================================================
print("\n[8/10] Evaluating models...")

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
    }
    print(f"\n{name}")
    print(pd.Series(result).to_string())
    print(classification_report(y_test, pred, zero_division=0))
    return result, pred

lr_result, lr_pred = evaluate("Logistic Regression", lr, X_test, y_test)
dt_result, dt_pred = evaluate("Decision Tree", dt, X_test, y_test)

results_df = pd.DataFrame([lr_result, dt_result])
results_df.to_csv(MODEL_RESULTS_FILE, index=False)

labels = sorted(y.unique())
for title, pred, filename in [
    ("Logistic Regression", lr_pred, "09_confusion_matrix_logistic.png"),
    ("Decision Tree", dt_pred, "10_confusion_matrix_tree.png"),
]:
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, aspect="auto")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"{title} — Confusion Matrix")
    ax.set_xlabel("Predicted role"); ax.set_ylabel("Actual role")
    plt.tight_layout(); plt.savefig(IMAGES_DIR / filename, dpi=160); plt.close()

joblib.dump(lr, LR_MODEL_FILE)
joblib.dump(dt, DT_MODEL_FILE)

# Save exact feature order and role demand tables so the app cannot drift from training.
metadata = {
    "skill_columns": SKILL_COLUMNS,
    "roles": sorted(y.unique().tolist()),
    "training_rows": int(len(clean)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "role_counts": {k: int(v) for k, v in y.value_counts().to_dict().items()},
    "overall_skill_demand_percent": {k: float(v) for k, v in overall_demand.to_dict().items()},
    "role_skill_demand_percent": {
        role: {k: float(v) for k, v in row.to_dict().items()}
        for role, row in role_skill.iterrows()
    },
    "quality": quality,
}
with open(METADATA_FILE, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

# ============================================================
# 10. VERIFIED SUMMARY
# ============================================================
print("\n[9/10] Verifying generated outputs...")
expected = [
    CLEANED_FILE, MODEL_DATA_FILE, MODEL_RESULTS_FILE,
    LR_MODEL_FILE, DT_MODEL_FILE, METADATA_FILE,
]
missing_outputs = [str(p) for p in expected if not p.exists()]
if missing_outputs:
    raise RuntimeError(f"Build finished with missing outputs: {missing_outputs}")

print("\n[10/10] BUILD COMPLETE")
print("  raw merged rows:     ", quality["raw_rows"])
print("  final target rows:   ", len(clean))
print("  model results:       ", MODEL_RESULTS_FILE)
print("  cleaned dataset:     ", CLEANED_FILE)
print("  models:              ", MODELS_DIR)
print("  charts:              ", IMAGES_DIR)
