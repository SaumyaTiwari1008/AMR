import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
df = pd.read_csv('cleaned_hospital_data.csv')

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1. Top 10 most prescribed drugs
top_drugs = df['Name of Drug'].value_counts().head(10)
axes[0, 0].barh(top_drugs.index[::-1], top_drugs.values[::-1], color="#4C72B0")
axes[0, 0].set_title("Top 10 Most Prescribed Antibiotics")
axes[0, 0].set_xlabel("Number of prescriptions")

# 2. AWaRe category distribution
aware_counts = df['AWaRe_Category'].value_counts()
axes[0, 1].bar(aware_counts.index, aware_counts.values, color=["#DD8452", "#55A868", "#C44E52"])
axes[0, 1].set_title("Prescriptions by WHO AWaRe Category")
axes[0, 1].set_ylabel("Count")

# 3. Age distribution by AWaRe risk category
sns.boxplot(data=df, x="AWaRe_Category", y="Age", ax=axes[1, 0], palette="Set2")
axes[1, 0].set_title("Age Distribution by AWaRe Category")

# 4. High-risk (Watch/Reserve) rate by age group
df['age_group'] = pd.cut(df['Age'], bins=[0, 18, 40, 60, 90], labels=["0-18", "19-40", "41-60", "61-90"])
risk_by_age = df.groupby('age_group', observed=True)['high_risk_category'].mean()
axes[1, 1].bar(risk_by_age.index.astype(str), risk_by_age.values, color="#8172B2")
axes[1, 1].set_title("Watch/Reserve Prescription Rate by Age Group")
axes[1, 1].set_ylabel("Proportion Watch/Reserve")

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150)
print("Saved eda_overview.png")
print("\nWatch/Reserve rate by age group:")
print(risk_by_age.round(3))