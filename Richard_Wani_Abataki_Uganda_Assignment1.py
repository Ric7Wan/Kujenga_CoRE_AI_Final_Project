# ============================================================
# Project: Analyzing The World Happiness Report Data
# Description: This project involves analyzing the World Happiness Report data
# to uncover insights about global happiness levels, identify key factors
# contributing to happiness, and visualize the findings through plots.
# ============================================================

# ---------------
# LIBRARY IMPORTS
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# ---------------------------
# SETTING A WORKING DIRECTORY
PROJECT_DIR = Path(r"C:/Users/rabataki/Desktop/Notes/Projects - Kujenga CoRE AI")
os.chdir(PROJECT_DIR)
print(f"Working directory set to: {os.getcwd()}") # Verifying the working directory

# ---------------------------------------
# LOADING THE WORLD HAPPINESS REPORT DATA
world_happiness_data = pd.read_csv("HappinessData.csv", delimiter=';')
print(f"Data loaded. Shape: {world_happiness_data.shape}")
display(world_happiness_data.head()) # Displaying the first few rows of the World Happiness Report data

# -----------------------------------
# RENAMING FIELD NAMES IN THE DATASET
world_happiness_data.rename(columns={
    'Life Ladder': 'Happiness',
    'Log GDP per capita': 'LogGDP',
    'Social support': 'SocialSupport',
    'Healthy life expectancy at birth': 'LifeExp',
    'Freedom to make life choices': 'Freedom',
    'Generosity': 'Generosity',
    'Perceptions of corruption': 'Corruption'
}, inplace=True)

print("\nRenamed columns:")
print(world_happiness_data.columns.tolist())

# ----------------------------
# DATA INSPECTION AND CLEANING
# 1. Checking for data-types of each field
display(world_happiness_data.dtypes.to_frame(name='Data Type'))

# 2. Checking for missing values
print("\nMissing values per column:")
print(world_happiness_data.isnull().sum())

# 3. Checking for duplicates
duplicates = world_happiness_data.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")

# --------------------------------
# FILTERING DATA FOR THE YEAR 2018
world_happiness_data_2018 = world_happiness_data[world_happiness_data['Year'] == 2018].copy()
print(f"\nData for 2018: {world_happiness_data_2018.shape[0]} rows")

# -------------------------------------------------------------------------
# SIMPLE LINEAR REGRESSION: CHOOSING THE 'SocialSupport' PREDICTOR VARIABLE
x_name = 'SocialSupport'
y_name = 'Happiness'

# Removing rows where either x or y is missing for the regression (incase they exist)
reg_df = world_happiness_data_2018[[x_name, y_name]].dropna().copy()
print(f"\nNumber of complete cases for {x_name} and {y_name}: {len(reg_df)}")

x = reg_df[x_name]
y = reg_df[y_name]

# Fitting the best line
# Step 1: Shift both variables by their means
x_mean = x.mean()
y_mean = y.mean()
x_shifted = x - x_mean
y_shifted = y - y_mean

# Step 2: Compute slope m for the shifted data (line through origin)
m_best = np.sum(x_shifted * y_shifted) / np.sum(x_shifted ** 2)

# Step 3: Convert back to original coordinates to get intercept k
k_best = y_mean - m_best * x_mean

print(f"\nBest fitting line: Happiness = {m_best:.3f} * {x_name} + {k_best:.2f}")

# ---------------------------------------
# PLOTTING THE DATA AND THE BEST FIT LINE
plt.figure(figsize=(8,6))
plt.scatter(x, y, alpha=0.6, color='gray', edgecolors='k', label='Countries (2018)')

# Creating a range of x values for the line
x_line = np.linspace(x.min(), x.max(), 100)
y_line = m_best * x_line + k_best
plt.plot(x_line, y_line, 'r-', linewidth=2, label=f'Line: y = {m_best:.3f}x + {k_best:.2f}')

# labelling a few countries
for country in ['United States', 'United Kingdom', 'Finland', 'Yemen', 'Benin']:
    row = world_happiness_data_2018[world_happiness_data_2018['Country name'] == country]
    if not row.empty and not row[x_name].isna().any() and not row[y_name].isna().any():
        cx = row[x_name].iloc[0]
        cy = row[y_name].iloc[0]
        plt.plot(cx, cy, 'ko', markersize=8)  # highlight
        plt.text(cx + 0.005, cy + 0.05, country, fontsize=9)

plt.xlabel(f'{x_name} (0-1 scale)')
plt.ylabel(f'{y_name} (0-10 scale)')
plt.title(f'{y_name} vs. {x_name}, 2018')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ------------------------------------------
# INTERPRETATION AND CAUTION ABOUT CAUSALITY
print("\nInterpretation:")
print(f"On average, a 0.1 increase in {x_name} is associated with an increase of about {m_best*0.1:.2f} points in {y_name}.")
print("This suggests a strong positive correlation between social support and happiness.")

print("\nWhy correlation does not imply causation:")
print("One possible explanation is reverse causation: happier people might be more likely to build and maintain strong social networks, so happiness could be driving social support, not the other way around.")
print("Another explanation is a confounding variable: wealthier countries tend to have both better social safety nets (which increase social support) and higher happiness. Without controlling for GDP, we cannot be sure which factor is truly causal.")
print("Therefore, while the relationship is clear, we cannot claim that increasing social support will directly cause happiness to rise in every context.")

# ------------------------------------------------------------
# COMPARING WITH STATSMODELS TO CONFIRM OUR MANUAL CALCULATION
from statsmodels.formula.api import ols
model = ols('Happiness ~ SocialSupport', data=reg_df).fit()
print("\nStatsmodels parameters:")
print(model.params)


# ====================================================
# EXTRA: MULTIPLE LINEAR REGRESSION (FURTHER ANALYSIS)
# ====================================================
# In addition to the simple linear regression, we explore a multiple linear
# regression model that includes several predictors simultaneously. This allows
# us to understand the unique contribution of each variable while controlling
# for the others. It helps address the confounding issue mentioned earlier.

# Choosing multiple predictors: SocialSupport, LogGDP, Freedom
predictors = ['SocialSupport', 'LogGDP', 'Freedom']
target = 'Happiness'

# Creating a dataset with complete cases for all predictors and target
multi_reg_df = world_happiness_data_2018[predictors + [target]].dropna().copy()
print(f"\nNumber of complete cases for multiple regression: {len(multi_reg_df)}")

# -----------
# MLR FORMULA
formula = target + ' ~ ' + ' + '.join(predictors)
print(f"\nFormula: {formula}")

# Fitting the multiple regression model
multi_model = ols(formula, data=multi_reg_df).fit()

# Printing the summary
print("\nMultiple Regression Summary:")
print(multi_model.summary())

# ------------------------------------------
# DETAILED INTERPRETATION OF COEFFICIENTS
print("\nDetailed Interpretation of Coefficients:")
print("----------------------------------------")

# Model overview
print(f"\n1. Model Overview:")
print(f"   - Number of countries used: {multi_reg_df.shape[0]}")
print(f"   - R-squared: {multi_model.rsquared:.3f}")
print(f"   - Adjusted R-squared: {multi_model.rsquared_adj:.3f}")
print(f"   - F-statistic: {multi_model.fvalue:.2f} (p-value: {multi_model.f_pvalue:.2e})")
print(f"   The model explains {multi_model.rsquared*100:.1f}% of the variation in happiness scores.")
print("     The overall model is statistically significant (p < 0.001).")

# Coefficient interpretation
print("\n2. Coefficient Interpretation (holding all other predictors constant):")
print("   ----------------------------------------------------------------")
for pred in predictors:
    coef = multi_model.params[pred]
    pval = multi_model.pvalues[pred]
    ci_low, ci_high = multi_model.conf_int().loc[pred]
    
    # Significance
    stars = ""
    if pval < 0.001:
        stars = "***"
    elif pval < 0.01:
        stars = "**"
    elif pval < 0.05:
        stars = "*"
    
    print(f"\n   {pred}:")
    print(f"      Coefficient = {coef:.3f} {stars}")
    print(f"      95% confidence interval: [{ci_low:.3f}, {ci_high:.3f}]")
    print(f"      p-value = {pval:.4f}")
    
    # Interpretation
    if pred == 'SocialSupport':
        print(f"      A one‑unit increase in social support (e.g., from 0 to 1) is associated with an increase of {coef:.3f} points in happiness, after accounting for GDP and freedom.")
    elif pred == 'LogGDP':
        print(f"      A one‑unit increase in log GDP per capita is associated with an increase of {coef:.3f} points in happiness, controlling for social support and freedom.")
    elif pred == 'Freedom':
        print(f"      A one‑unit increase in freedom (0‑1 scale) is associated with an increase of {coef:.3f} points in happiness, holding social support and GDP constant.")
    
    if pval < 0.05:
        print(f"      This effect is statistically significant at the 5% level.")
    else:
        print(f"      This effect is not statistically significant at the 5% level.")

# ---------------------------------
# Comparison with simple regression
print("\n3. Comparison with Simple Regression:")
simple_coef = model.params['SocialSupport']
print(f"   Simple regression (only SocialSupport): coefficient = {simple_coef:.3f}")
print(f"   Multiple regression (controlling for LogGDP and Freedom): coefficient = {multi_model.params['SocialSupport']:.3f}")
print("   The coefficient for SocialSupport decreased by more than half when we added LogGDP and Freedom.")
print("   This suggests that part of the apparent effect of social support on happiness is actually driven by economic prosperity and freedom.")
print("   In other words, social support and happiness are correlated, but the relationship is partly explained by other factors.")







