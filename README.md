# Predicting Old‑Age Financial Preparedness in Uganda: *A Machine Learning Analysis of FinScope 2023 Data*

## Project Overview

This project uses the **FinScope Uganda 2023** survey data to predict which adults (16+ years) are financially unprepared for old age. The target variable is self‑reported confidence in old‑age financial planning (`e9_1`), binarised into **Prepared** (very/somewhat confident) and **Unprepared** (not confident). Three machine learning models are compared: logistic regression (baseline), Random Forest, and XGBoost. The goal is to identify key predictors and provide actionable policy insights for Uganda’s National Financial Inclusion Strategy.

## Data Source

The dataset is the **FinScope Uganda 2023** dataset, provided by Financial Sector Deepening (FSD) Uganda. It contains 3,176 observations and 686 variables. Only 27 variables with **no missing values** were selected, covering demographics, financial access, money management, and saving/borrowing habits.

## Key Findings

- **Strongest positive predictors** of being finacially prepared for old-age:  
  - Saving money in the past 12 months  
  - Trying different savings options 
  - Keeping track of money
  - Having discretionary cash
  - Older age
- **Negative predictors** of being finacially prepared for old-age:  
  - Having a disability  
  - Low education 
  - Being a homemaker, unemployed, or a student

All three models performed similarly (AUC ≈ 0.76). The simple logistic regression is sufficient for interpretation and policy guidance.

## Repository Contents

- `Richard_Wani_Abataki_Uganda_final_project.ipynb` – main Jupyter notebook with full analysis  
- `README.md` – this file   
- `FinScope-2023_Dataset_Final.xlsx` – data file

## How to Run

1. **Install dependencies** (preferably in a virtual environment):  
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost statsmodels shap
