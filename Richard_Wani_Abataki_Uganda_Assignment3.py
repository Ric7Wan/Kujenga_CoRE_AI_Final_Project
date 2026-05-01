"""
Assignment: Evaluating a Coach's Claim about High-Altitude Training
Course: Hypothesis Testing with Two-Sample t-Test

BEST PRACTICE:
- First test for equality of variances using Levene's test.
- Then choose the appropriate t-test:
    * equal_var=True  if variances are NOT significantly different (p_var >= 0.05)
    * equal_var=False if variances ARE significantly different (p_var < 0.05)
- This ensures the most accurate p-value and t-statistic.
"""

import numpy as np
from scipy.stats import ttest_ind, levene
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Data provided in the assignment (25 athletes per group)
# ------------------------------------------------------------
HA = [1931.2, 1928.4, 1942.1, 1919.7, 1935.3,
      1922.8, 1917.4, 1940.9, 1938.2, 1926.5,
      1933.1, 1924.6, 1930.4, 1918.9, 1936.7,
      1921.3, 1941.5, 1934.2, 1916.8, 1929.9,
      1937.4, 1923.1, 1932.8, 1927.6, 1919.3]

SL = [1958.6, 1961.9, 1949.5, 1965.2, 1953.8,
      1962.3, 1947.9, 1956.7, 1970.1, 1959.4,
      1963.8, 1950.7, 1966.4, 1948.8, 1961.2,
      1957.9, 1972.6, 1960.5, 1954.1, 1968.3,
      1952.7, 1971.4, 1955.9, 1964.8, 1958.1]

# ------------------------------------------------------------
# 2. Define hypotheses and test direction
# ------------------------------------------------------------
print("=" * 60)
print("HYPOTHESIS TESTING FOR HIGH-ALTITUDE TRAINING EFFECT")
print("=" * 60)

print("\nCoach's claim: High-altitude training improves performance (faster times).")
print("Let μ_HA = population mean time for high-altitude group")
print("    μ_SL = population mean time for sea-level group")

print("\nNull hypothesis (H₀): μ_HA >= μ_SL  (high-altitude does NOT lead to faster times)")
print("Alternative hypothesis (H₁): μ_HA < μ_SL  (high-altitude leads to faster times)")
print("\n=> One-sided test (alternative = 'less') because the claim is directional.")

# ------------------------------------------------------------
# 3. Test for equality of variances (Levene's test)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 1: Testing Equality of Variances")
print("=" * 60)

stat_var, p_var = levene(HA, SL)
print(f"Levene's test statistic = {stat_var:.4f}")
print(f"p-value for variance equality = {p_var:.6f}")

alpha_var = 0.05
if p_var >= alpha_var:
    var_decision = "Fail to reject equal variances"
    equal_var = True
    print(f"Result: {var_decision} (p >= {alpha_var}). Using pooled t-test (equal_var=True).")
else:
    var_decision = "Reject equal variances"
    equal_var = False
    print(f"Result: {var_decision} (p < {alpha_var}). Using Welch's t-test (equal_var=False).")

# ------------------------------------------------------------
# 4. Perform one-sided t-test with the chosen equal_var setting
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Two-Sample t-Test (One-Sided)")
print("=" * 60)

t_stat, p_value = ttest_ind(HA, SL, alternative='less', equal_var=equal_var)
print(f"t-statistic = {t_stat:.4f}")
print(f"p-value     = {p_value:.6f}")
print(f"Used equal_var = {equal_var}")

# ------------------------------------------------------------
# 5. Decision using alpha = 0.05
# ------------------------------------------------------------
alpha_test = 0.05
print(f"\nSignificance level α = {alpha_test}")
if p_value < alpha_test:
    decision = "Reject H₀"
    conclusion = "High-altitude training significantly improves performance (faster times)."
else:
    decision = "Fail to reject H₀"
    conclusion = "No significant evidence that high-altitude training improves performance."

print(f"Decision: {decision}")
print(f"Conclusion: {conclusion}")

# ------------------------------------------------------------
# 6. Answer all assignment questions explicitly
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("ANSWERS TO ASSIGNMENT QUESTIONS")
print("=" * 60)

print("\nQ1: What does the p-value indicate about the coach’s claim?")
print(f"    The p-value is {p_value:.6f}, which is far below 0.05.")
print("    This indicates that if the null hypothesis were true (no real difference or HA slower),")
print("    the probability of observing such a large difference in favour of HA is extremely low.")
print("    Therefore, the data provide strong evidence supporting the coach’s claim.")

print("\nQ2: Should you reject or fail to reject the null hypothesis?")
print(f"    {decision} because p-value ({p_value:.6f}) < α ({alpha_test}).")

print("\nQ3: Do the results support the idea that high-altitude training improves performance?")
print("    Yes. High-altitude trained athletes are statistically significantly faster (lower times).")

# ------------------------------------------------------------
# 7. Visualizations (boxplot and histogram)
# ------------------------------------------------------------
print("\nGenerating visualizations... (close the plots to continue)")

# Boxplot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.boxplot([HA, SL], labels=['High Altitude (HA)', 'Sea Level (SL)'])
plt.ylabel('Time (seconds)')
plt.title('Boxplot of Race Times by Training Altitude')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Histogram overlay
plt.subplot(1, 2, 2)
plt.hist(HA, bins=8, alpha=0.6, label='High Altitude', color='blue', edgecolor='black')
plt.hist(SL, bins=8, alpha=0.6, label='Sea Level', color='orange', edgecolor='black')
plt.xlabel('Time (seconds)')
plt.ylabel('Frequency')
plt.legend()
plt.title('Histogram of Race Times')
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 8. Discussion of visual observations
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("VISUAL OBSERVATIONS")
print("=" * 60)

print("- Boxplot: The median time for HA (approx. 1928 s) is clearly lower than for SL (approx. 1959 s).")
print("  The entire interquartile range of HA lies below that of SL, with no overlap.")
print("- Histogram: The HA distribution is shifted leftwards (toward faster times) compared to SL.")
print("  Most HA times fall between 1915–1945 s, while SL times are mostly between 1945–1975 s.")
print("- The visual separation is large and consistent, confirming the statistical test result.")
print("  The difference is not only statistically significant but also practically meaningful")
print("  (about 30 seconds faster on average).")

print("\n" + "=" * 60)
print("End of analysis. Submit your answers as required.")
print("=" * 60)