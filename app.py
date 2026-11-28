from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

CLEANED_FILE = PROCESSED_DIR / "cleaned_dataset.csv"
RESULTS_FILE = BASE_DIR / "model_results.csv"
METADATA_FILE = MODELS_DIR / "model_metadata.json"
LR_MODEL_FILE = MODELS_DIR / "logistic_regression.pkl"
DT_MODEL_FILE = MODELS_DIR / "decision_tree.pkl"

st.set_page_config(page_title="Data Career Intelligence", page_icon="📊", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(CLEANED_FILE)

@st.cache_data
def load_results():
    return pd.read_csv(RESULTS_FILE)

@st.cache_data
def load_metadata():
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_models():
    return joblib.load(LR_MODEL_FILE), joblib.load(DT_MODEL_FILE)

try:
    df = load_data()
    results = load_results()
    metadata = load_metadata()
    lr_model, dt_model = load_models()
except FileNotFoundError as exc:
    st.error(f"Missing project output: {exc}")
    st.code("python build_project.py")
    st.stop()

SKILLS = metadata["skill_columns"]
ROLES = metadata["roles"]


def build_skill_vector(selected_skills):
    return pd.DataFrame([{skill: int(skill in selected_skills) for skill in SKILLS}], columns=SKILLS)


def skill_gap(target_role, current_skills, top_n=7):
    demand_pct = pd.Series(metadata["role_skill_demand_percent"][target_role], dtype=float)
    demand_pct = demand_pct[demand_pct > 0].sort_values(ascending=False)
    weights = demand_pct / 100.0
    owned = [s for s in demand_pct.index if s in current_skills]
    total_weight = weights.sum()
    owned_weight = weights.loc[owned].sum() if owned else 0.0
    match = float(owned_weight / total_weight * 100) if total_weight > 0 else 0.0
    missing = demand_pct.drop(owned, errors="ignore").head(top_n)
    return match, missing

st.sidebar.title("Data Career Intelligence")
page = st.sidebar.radio(
    "Choose page",
    ["Job Role Prediction", "Skill Gap Analyzer", "Market Overview", "Model Performance", "About"],
)

st.title("📊 Data Career Intelligence")
st.caption("Job Market Analysis & Skill Gap Recommendation")

if page == "Job Role Prediction":
    st.header("Job Role Prediction")
    st.write("Select your technical skills. The model predicts which of the four target careers your skill profile most closely resembles.")
    selected = st.multiselect("Your current skills", SKILLS)
    model_name = st.selectbox("Prediction model", ["Logistic Regression", "Decision Tree"])
    if st.button("Predict Job Role", type="primary"):
        if not selected:
            st.warning("Select at least one skill.")
        else:
            model = lr_model if model_name == "Logistic Regression" else dt_model
            X_input = build_skill_vector(selected)
            prediction = model.predict(X_input)[0]
            st.success(f"Predicted role: **{prediction}**")
            if hasattr(model, "predict_proba"):
                probs = pd.DataFrame({"Role": model.classes_, "Probability (%)": model.predict_proba(X_input)[0] * 100})
                probs["Probability (%)"] = probs["Probability (%)"].round(1)
                probs = probs.sort_values("Probability (%)", ascending=False)
                st.dataframe(probs, hide_index=True, use_container_width=True)
                st.bar_chart(probs, x="Role", y="Probability (%)")
            st.caption("This prediction describes similarity to skill patterns in the dataset; it is not a hiring or career-eligibility decision.")

elif page == "Skill Gap Analyzer":
    st.header("Skill Gap Analyzer")
    target = st.selectbox("Target career", ROLES)
    current = st.multiselect("Your current skills", SKILLS)
    if st.button("Analyze Skill Gap", type="primary"):
        score, missing = skill_gap(target, current)
        st.metric("Market-weighted skill match", f"{score:.1f}%")
        st.progress(min(max(int(round(score)), 0), 100))
        st.subheader("Recommended next skills")
        if missing.empty:
            st.success("No missing skills were identified from the selected technical-skill taxonomy.")
        else:
            rec = missing.rename("Demand (%)").reset_index().rename(columns={"index": "Skill"})
            rec["Demand (%)"] = rec["Demand (%)"].round(1)
            st.dataframe(rec, hide_index=True, use_container_width=True)
            st.bar_chart(rec, x="Skill", y="Demand (%)")
        st.caption("Recommendations are ranked by how frequently each missing skill appears in postings for the selected role.")

elif page == "Market Overview":
    st.header("Market Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Target-role jobs analyzed", f"{len(df):,}")
    c2.metric("Most common role", df["target_role"].value_counts().idxmax())
    overall = pd.Series(metadata["overall_skill_demand_percent"], dtype=float).sort_values(ascending=False)
    c3.metric("Top technical skill", overall.index[0])

    role_counts = df["target_role"].value_counts().rename_axis("Role").reset_index(name="Jobs")
    st.subheader("Role distribution")
    st.bar_chart(role_counts, x="Role", y="Jobs")

    st.subheader("Top technical skills")
    top = overall.head(12).rename("Demand (%)").reset_index().rename(columns={"index": "Skill"})
    st.bar_chart(top, x="Skill", y="Demand (%)")

    role = st.selectbox("Explore one role", ROLES)
    role_demand = pd.Series(metadata["role_skill_demand_percent"][role], dtype=float).sort_values(ascending=False).head(10)
    role_df = role_demand.rename("Demand (%)").reset_index().rename(columns={"index": "Skill"})
    st.subheader(f"Top skills — {role}")
    st.bar_chart(role_df, x="Skill", y="Demand (%)")

elif page == "Model Performance":
    st.header("Model Performance")
    display = results.copy()
    for col in ["accuracy", "precision_macro", "recall_macro", "macro_f1"]:
        display[col] = (display[col] * 100).round(1)
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.write("**Primary comparison metric:** Macro F1, because the four target roles are not perfectly balanced.")
    st.image(str(BASE_DIR / "images" / "09_confusion_matrix_logistic.png"), caption="Logistic Regression confusion matrix")
    st.image(str(BASE_DIR / "images" / "10_confusion_matrix_tree.png"), caption="Decision Tree confusion matrix")

else:
    st.header("About")
    st.markdown(
        """
        **Data Career Intelligence** studies four target roles: Data Analyst, Data Scientist, Data Engineer, and Machine Learning Engineer.

        The project uses real Kaggle/LinkedIn-derived job-posting data to:
        - measure technical-skill demand,
        - compare role-specific skill profiles,
        - classify roles from skill features,
        - recommend missing high-demand skills for a target career.

        **Important limitations:** the source is a short 2024 snapshot, is geographically concentrated, and skill mentions do not measure proficiency or guarantee hiring relevance.
        """
    )
