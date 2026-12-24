# Data Science, AI & ML Job Salaries Analysis and Prediction

## 🚀 Live Streamlit Application

Try the interactive application here:

[Data Science Job Salaries – Salary Analysis and Prediction](https://data-science-job-salaries.streamlit.app/)

## 1. Project Overview

This project analyzes salaries in the Data Science, Artificial Intelligence (AI), and Machine Learning (ML) fields using Python, SQL, and Machine Learning.

The main objective is to explore salary trends, identify factors associated with salary differences, and develop a Machine Learning model to estimate annual salaries based on job-related and company-related features.

The project also includes an interactive Streamlit application that allows users to explore the dataset and predict estimated salaries.

## 2. Problem Definition

The Data Science and AI job markets are growing, but salaries can vary depending on several factors, including job title, experience level, employment type, company size, and geographical location.

This project aims to answer questions such as:

- What is the average salary in Data Science and AI-related jobs?
- How does experience level affect salary?
- Which job titles and company locations offer higher salaries?
- Does remote work arrangement relate to salary differences?
- Can Machine Learning predict salaries using job and company characteristics?

## 3. Dataset

**Dataset:** Salaries for Data Science Jobs  
**Source:** Kaggle — `adilshamim8/salaries-for-data-science-jobs`  
**Period covered:** 2020–2025  
**Number of records:** 151,445 rows  
**Number of columns:** 11

The dataset contains information about job titles, experience levels, employment types, salaries, remote work arrangements, employee residences, company locations, and company sizes.

## 4. Tools and Technologies

- **Python:** Data cleaning, analysis, visualization, and Machine Learning.
- **Pandas & NumPy:** Data manipulation and processing.
- **Matplotlib & Seaborn:** Data visualization.
- **MySQL:** Database storage and SQL analysis.
- **Scikit-learn:** Data preprocessing, model training, and evaluation.
- **Streamlit:** Interactive web application.
- **Jupyter Notebook:** Project development and experimentation.

## 5. Project Workflow

### 5.1 Data Cleaning and Preparation
- Loaded and explored the original dataset.
- Checked for missing values and duplicate records.
- Performed data cleaning and preprocessing.
- Saved the cleaned dataset for further analysis.

### 5.2 SQL Analysis
- Created a MySQL database named `salaries_analysis`.
- Imported the cleaned dataset into MySQL.
- Performed SQL queries to investigate salary trends, job opportunities, experience levels, remote work, and company characteristics.
- Validated the number of records between Python and MySQL.

### 5.3 Exploratory Data Analysis (EDA)
Explored the dataset through statistical analysis and visualizations, including:

- Salary distribution.
- Average salary by experience level.
- Average salary by company size.
- Average salary by remote work arrangement.
- Highest-paying job titles.
- Job opportunities by company location.

### 5.4 Machine Learning

Developed and evaluated five regression models to predict annual salaries.

**Selected Model:** Linear Regression (Model 2)

The model was selected based on its overall evaluation results.

Evaluation metrics:

| Metric | Result |
|---|---:|
| MAE | $40,924.21 |
| MSE | 2,646,648,358.22 |
| RMSE | $51,445.59 |
| R² Score | 0.33245 |

The model explains approximately 33.25% of the variation in salaries.

### 5.5 Streamlit Application

Developed an interactive application that allows users to:

- View the project overview.
- Explore the cleaned dataset.
- Interact with salary-related visualizations.
- Enter job and company characteristics to estimate an annual salary.
- Review the selected Machine Learning model's evaluation metrics.

Predictions are estimates based on historical data and do not guarantee actual market salaries.

## 6. Project Structure

```text
Data Science jobs/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── salaries.csv
├── salaries_cleaned.csv
├── Data Dictionary.csv
├── salaries_analysis.sql
│
├── Data_Science_AI_ML_Job_Salaries_in_2025.ipynb
├── Data_Science_AI_ML_Job_Salaries_Final_Report.pdf
├── Data_Science_AI_ML_Job_Salaries_Final_Presentation.pptx
│
└── models/
    ├── best_model.pkl
    └── .gitkeep    
```

## 7. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 8. Future Improvements

- Improve model performance through additional feature engineering and hyperparameter tuning.
- Explore additional features that may explain salary variations.
- Experiment with more advanced regression algorithms.
- Enhance the Streamlit application with additional interactive features.

## 9. Conclusion

This project combines data cleaning, SQL analysis, exploratory data analysis, and Machine Learning to investigate salaries in the Data Science and AI job market.

It demonstrates a complete data science workflow, from raw dataset preparation to building an interactive salary prediction application.
