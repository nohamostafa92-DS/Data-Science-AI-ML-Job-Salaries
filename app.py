import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Page configuration
st.set_page_config(
    page_title="Data Science Job Salaries",
    page_icon="📊",
    layout="wide"
)

# Main title
st.title("📊 Data Science, AI & ML Job Salaries Analysis")

st.subheader("Salary Analysis and Prediction Application")

st.markdown("---")

# Project Overview
st.header("1. Project Overview")

st.write("""
The purpose of this project is to analyze salaries in the Data Science,
Artificial Intelligence, and Machine Learning fields.

The project explores salary trends based on job titles, experience levels,
employment types, company sizes, geographical locations, and remote work
arrangements.

It also applies Machine Learning techniques to predict salaries based
on job characteristics.
""")

# Dataset Information
st.header("2. Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", "151,445")

with col2:
    st.metric("Unique Job Titles", "422")

with col3:
    st.metric("Dataset Period", "2020–2025")

# Technologies
st.header("3. Technologies Used")

st.write("""
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- MySQL
- Scikit-learn
- Streamlit
""")

st.markdown("---")

st.info(
    "Use the application to explore salary insights, "
    "understand machine learning performance, and predict salaries."
)
# ==========================================
# 4. Load Cleaned Dataset
# ==========================================

st.markdown("---")
st.header("4. Dataset Preview")

@st.cache_data
def load_data():
    df = pd.read_csv("salaries_cleaned.csv")
    return df

df = load_data()

st.success("Dataset loaded successfully!")

st.write("Dataset Shape:", df.shape)

st.write("Dataset Preview:")

st.dataframe(df.head(10))
# ==========================================
# 5. Insights Dashboard
# ==========================================

st.markdown("---")

st.header("5. Salary Insights & Analysis")

st.write("""
Explore salary patterns across Data Science,
Artificial Intelligence, and Machine Learning jobs.
""")

# 5.1 Salary Distribution

st.subheader("5.1 Salary Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

sns.histplot(
    df["salary_in_usd"],
    bins=50,
    kde=True,
    ax=ax
)

ax.set_title("Distribution of Salaries (USD)")
ax.set_xlabel("Salary (USD)")
ax.set_ylabel("Number of Jobs")

st.pyplot(fig)

st.write("""
**Insight:** This chart shows how salaries are distributed
across the dataset. It helps identify the most common salary
ranges and whether the distribution is skewed.
""")
# 5.2 Average Salary by Experience Level

st.subheader("5.2 Average Salary by Experience Level")

experience_salary = (
    df.groupby("experience_level")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=experience_salary.index,
    y=experience_salary.values,
    ax=ax
)

ax.set_title("Average Salary by Experience Level")
ax.set_xlabel("Experience Level")
ax.set_ylabel("Average Salary (USD)")

# Display salary values on bars
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

st.pyplot(fig)

st.write("""
**Insight:** This chart compares average salaries across
different experience levels.

It helps us understand how professional experience
is associated with salary differences.
""")
# 5.3 Average Salary by Company Size

st.subheader("5.3 Average Salary by Company Size")

company_salary = (
    df.groupby("company_size")["salary_in_usd"]
    .mean()
    .reindex(["S", "M", "L"])
)

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=company_salary.index,
    y=company_salary.values,
    ax=ax
)

ax.set_title("Average Salary by Company Size")
ax.set_xlabel("Company Size")
ax.set_ylabel("Average Salary (USD)")

ax.set_xticks(range(3))
ax.set_xticklabels(["Small", "Medium", "Large"])

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

st.pyplot(fig)

st.write("""
**Insight:** This chart compares average salaries across
small, medium, and large companies. It helps us explore
whether company size is associated with salary differences.
""")
# 5.4 Average Salary by Remote Work Category

st.subheader("5.4 Average Salary by Remote Work Category")

remote_salary = (
    df.groupby("remote_ratio")["salary_in_usd"]
    .mean()
    .reindex([0, 50, 100])
)

remote_labels = ["On-site", "Hybrid", "Fully Remote"]

fig, ax = plt.subplots(figsize=(10, 5))

sns.barplot(
    x=remote_labels,
    y=remote_salary.values,
    ax=ax
)

ax.set_title("Average Salary by Remote Work Category")
ax.set_xlabel("Remote Work Category")
ax.set_ylabel("Average Salary (USD)")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

st.pyplot(fig)

st.write("""
**Insight:** This chart compares average salaries across
on-site, hybrid, and fully remote jobs. It helps us explore
the relationship between work arrangements and salary levels.
""")
# 5.5 Top 10 Highest-Paying Job Titles

st.subheader("5.5 Top 10 Highest-Paying Job Titles")

top_jobs = (
    df.groupby("job_title")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(figsize=(12, 7))

sns.barplot(
    x=top_jobs.values,
    y=top_jobs.index,
    ax=ax
)

ax.set_title("Top 10 Highest-Paying Job Titles")
ax.set_xlabel("Average Salary (USD)")
ax.set_ylabel("Job Title")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

st.pyplot(fig)

st.write("""
**Insight:** This chart highlights the 10 job titles
with the highest average salaries in the dataset.

Some job titles may have very few records. Therefore,
the number of records should also be considered when
interpreting these salary averages.
""")
# 5.6 Job Opportunities by Company Location

st.subheader("5.6 Job Opportunities by Company Location")

top_locations = (
    df["company_location"]
    .value_counts()
    .head(10)
    .sort_values(ascending=True)
)

fig, ax = plt.subplots(figsize=(12, 7))

sns.barplot(
    x=top_locations.values,
    y=top_locations.index,
    ax=ax
)

ax.set_title("Top 10 Company Locations by Number of Jobs")
ax.set_xlabel("Number of Job Records")
ax.set_ylabel("Company Location")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

st.pyplot(fig)

st.write("""
**Insight:** This chart identifies the 10 company locations
with the highest number of job records in the dataset.

It helps us understand where Data Science, AI, and ML
job opportunities are most concentrated.
""")
# ==========================================
# 6. Salary Prediction
# ==========================================

st.markdown("---")
st.header("6. Salary Prediction")

# Load the saved machine learning pipeline
@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")

best_model = load_model()

st.success("Machine Learning model loaded successfully!")
# Salary Prediction Form

st.subheader("Enter Job Details")

st.write("Complete the information below to estimate an annual salary in USD.")

# Numerical inputs
work_year = st.selectbox(
    "Work Year",
    options=sorted(df["work_year"].unique(), reverse=True)
)

remote_ratio = st.selectbox(
    "Remote Work Arrangement",
    options=[0, 50, 100],
    format_func=lambda x: {
        0: "On-site",
        50: "Hybrid",
        100: "Fully Remote"
    }[x]
)

# Categorical inputs
experience_level = st.selectbox(
    "Experience Level",
    options=["EN", "MI", "SE", "EX"],
    format_func=lambda x: {
        "EN": "Entry-level",
        "MI": "Mid-level",
        "SE": "Senior-level",
        "EX": "Executive-level"
    }[x]
)

employment_type = st.selectbox(
    "Employment Type",
    options=sorted(df["employment_type"].unique())
)

job_title = st.selectbox(
    "Job Title",
    options=sorted(df["job_title"].unique())
)

employee_residence = st.selectbox(
    "Employee Residence",
    options=sorted(df["employee_residence"].unique())
)

company_location = st.selectbox(
    "Company Location",
    options=sorted(df["company_location"].unique())
)

company_size = st.selectbox(
    "Company Size",
    options=["S", "M", "L"],
    format_func=lambda x: {
        "S": "Small",
        "M": "Medium",
        "L": "Large"
    }[x]
)
# Prediction button

if st.button("Predict Salary"):

    input_data = pd.DataFrame({
        "work_year": [work_year],
        "experience_level": [experience_level],
        "employment_type": [employment_type],
        "job_title": [job_title],
        "employee_residence": [employee_residence],
        "remote_ratio": [remote_ratio],
        "company_location": [company_location],
        "company_size": [company_size]
    })

    prediction = best_model.predict(input_data)

    st.success(
        f"Estimated Annual Salary: ${prediction[0]:,.2f} USD"
    )
    st.caption(
    "Note: This prediction is an estimate based on historical "
    "salary data. Actual salaries may vary depending on market "
    "conditions, company policies, and individual qualifications."
)
    # ==========================================
# 7. Model Evaluation
# ==========================================

st.markdown("---")

st.header("7. Model Evaluation")

st.write("""
This section presents the performance of the selected
Machine Learning model using four evaluation metrics.
""")

st.subheader("Selected Model: Linear Regression (Model 2)")

# Display evaluation metrics

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("MAE", "$40,924.21")

with col2:
    st.metric("MSE", "2.65 Billion")

with col3:
    st.metric("RMSE", "$51,445.59")

with col4:
    st.metric("R² Score", "0.33245")

st.markdown("---")

st.subheader("Understanding the Evaluation Metrics")

st.write("""
- **MAE (Mean Absolute Error):** The average absolute difference
  between actual and predicted salaries.

- **MSE (Mean Squared Error):** Measures the average squared
  prediction errors and penalizes larger errors.

- **RMSE (Root Mean Squared Error):** Measures prediction error
  in USD, with greater sensitivity to large errors.

- **R² Score:** Indicates how much variation in salary is
  explained by the model. Our model explains approximately
  33.25% of the variation in salaries.
""")