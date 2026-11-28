# Data Dictionary

## Raw data

### `data/raw/job_postings.csv`
Important source columns:
- `job_link`: unique posting URL / merge key.
- `job_title`: original job title.
- `company`: employer name.
- `job_location`: posting location.
- `first_seen`: first-seen date in the dataset.
- `search_country`: country used in source collection.
- `job_level`: source-provided level field.
- `job_type`: source-provided work arrangement field.

### `data/raw/job_skills.csv`
- `job_link`: merge key.
- `job_skills`: comma-separated extracted skills.

### `data/raw/job_summary.csv`
- `job_link`: merge key.
- `job_summary`: full posting description.

## Processed fields

### `target_role`
Normalized into exactly one of:
- Data Analyst
- Data Scientist
- Data Engineer
- Machine Learning Engineer

The mapping is conservative: the job title must explicitly contain one of these target role phrases (or ML Engineer equivalent).

### `summary_normalized`
Lower-cased, whitespace-normalized job description used for duplicate-description detection.

### `summary_length`
Length of the job description in characters.

### Technical skill features
Forty binary (0/1) features are created, including Python, SQL, Excel, Tableau, Power BI, AWS, Azure, GCP, Spark, Snowflake, Machine Learning, TensorFlow, PyTorch, Docker, Kubernetes, Airflow, dbt, Kafka, and others.

- `1`: the canonical skill or one of its aliases appears in the extracted `job_skills` list.
- `0`: it does not appear.

### `technical_skill_count`
Number of selected canonical technical skills detected in the posting.

## Model target

`target_role` is the multiclass prediction target. The technical-skill binary columns are the model features.
