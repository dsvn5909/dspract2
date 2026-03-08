import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
# Sample data (replace this with your actual data)
group1 = [23, 25, 29, 34, 30]
group2 = [19, 20, 22, 25, 24]
group3 = [15, 18, 20, 21, 17]
group4 = [28, 24, 26, 30, 29]
# Combine all data into one list
all_data = group1 + group2 + group3 + group4
# Create corresponding group labels
group_labels = (
 ['Group1'] * len(group1) +
 ['Group2'] * len(group2) +
 ['Group3'] * len(group3) +
 ['Group4'] * len(group4)
)
# Perform one-way ANOVA
f_statistic, p_value = stats.f_oneway(group1, group2, group3, group4)
# Print ANOVA results
print("One-way ANOVA Results:")
print("F-statistic:", f_statistic)
print("P-value:", p_value)
# Perform Tukey-Kramer post-hoc test
tukey_results = pairwise_tukeyhsd(all_data, group_labels)
# Print Tukey-Kramer results
print("\nTukey-Kramer Post-Hoc Test:")
print(tukey_results)
