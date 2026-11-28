# Data Career Intelligence

**Job Market Analysis & Skill Gap Recommendation**

This project analyzes real Kaggle/LinkedIn-derived data-related job postings and focuses on four target roles:

- Data Analyst
- Data Scientist
- Data Engineer
- Machine Learning Engineer

## What the project does

1. Integrates three raw CSV files using `job_link`.
2. Audits missing values, duplicates, and reposted descriptions.
3. Cleans the data and conservatively normalizes four target job roles.
4. Engineers 40 canonical technical-skill features from extracted skill lists.
5. Produces EDA charts answering:
   - Which technical skills are most in demand?
   - How do skill profiles differ by role?
6. Trains Logistic Regression and Decision Tree multiclass classifiers.
7. Evaluates models with Accuracy, Macro Precision, Macro Recall, Macro F1, and confusion matrices.
8. Provides a Streamlit app for:
   - Job Role Prediction
   - Skill Gap Analysis
   - Market Overview
   - Model Performance

## Project structure

```text
Data_Career_Intelligence_Improved/
├── data/
│   ├── raw/
│   │   ├── job_postings.csv
│   │   ├── job_skills.csv
│   │   └── job_summary.csv
│   └── processed/
│       ├── cleaned_dataset.csv
│       └── model_dataset.csv
├── images/
├── models/
├── app.py
├── build_project.py
├── pipeline_data_career.ipynb
├── presentation_slides_outline.md
├── presentation_and_QA.md
├── data_dictionary.md
├── model_results.csv
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Build / retrain the project

```bash
python build_project.py
```

This command verifies the raw files, cleans the data, creates features/charts, trains both models, evaluates them, and saves all outputs.

## Run the app

```bash
streamlit run app.py
```

## Scope and limitations

The source is a short snapshot of 2024 job postings rather than a full-year or globally representative labor-market census. Findings describe patterns in the available postings. The Skill Gap Analyzer is a career-exploration tool, not a hiring decision system.

## Verified build results (real uploaded Kaggle files)

After running `python build_project.py` on the included raw files:

- Raw merged rows: **12,217**
- Duplicate summaries detected before cleaning: **2,556**
- Final retained target-role rows: **3,530**
  - Data Analyst: **1,490**
  - Data Engineer: **1,116**
  - Data Scientist: **698**
  - Machine Learning Engineer: **226**
- Top selected technical skills in the retained data:
  - SQL: **65.8%**
  - Python: **61.8%**
  - Machine Learning: **38.0%**
  - Data Visualization: **34.0%**
  - Statistics: **28.4%**
- Logistic Regression: Accuracy **78.3%**, Macro F1 **74.1%**
- Decision Tree: Accuracy **69.1%**, Macro F1 **62.5%**

These values are generated from the real files included under `data/raw/`, not synthetic/mock data.
