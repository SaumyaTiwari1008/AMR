import pandas as pd

df=pd.read_csv('Hospital Dataset.csv') #dataframe loads dataset
print(df.shape)
print(df.info())
print(df.head(10))
print(df['Name of Drug'].unique())
print(df['Diagnosis'].unique())

print(df['Age'].unique())
print(df['Duration (days)'].unique())
print(df['Gender'].unique())
print(df['Route'].unique())
print(df['Frequency'].unique())
print(df['Dosage (gram)'].unique())

# Remove stray header rows that got pulled in as data
junk_values = ['Age', 'Duration', 'Duration (days)', 'Sex', 'Route',
               'Freq', 'Frequency', 'Drugs', 'Name of Drug',
               'Dosage', 'Dosage (gram)']

df_clean = df[~df.isin(junk_values).any(axis=1)].copy()

print("Before cleaning:", df.shape)
print("After cleaning:", df_clean.shape)

# Convert numeric-looking columns from text to actual numbers
df_clean['Age'] = pd.to_numeric(df_clean['Age'], errors='coerce')
df_clean['Duration (days)'] = pd.to_numeric(df_clean['Duration (days)'], errors='coerce')
df_clean['Dosage (gram)'] = pd.to_numeric(df_clean['Dosage (gram)'], errors='coerce')

print(df_clean[['Age', 'Duration (days)', 'Dosage (gram)']].describe())
print("Any NaNs after conversion?")
print(df_clean[['Age', 'Duration (days)', 'Dosage (gram)']].isna().sum())

# Convert numeric-looking columns from text to actual numbers
df_clean['Age'] = pd.to_numeric(df_clean['Age'], errors='coerce')
df_clean['Duration (days)'] = pd.to_numeric(df_clean['Duration (days)'], errors='coerce')
df_clean['Dosage (gram)'] = pd.to_numeric(df_clean['Dosage (gram)'], errors='coerce')

print(df_clean[['Age', 'Duration (days)', 'Dosage (gram)']].describe())
print("Any NaNs after conversion?")
print(df_clean[['Age', 'Duration (days)', 'Dosage (gram)']].isna().sum())

# Map spelling variants to one correct drug name
drug_name_fixes = {
    'ceftiaxone': 'ceftriaxone',
    'cefteiaxone': 'ceftriaxone',
    'cefexime': 'cefixime',
    'ceftazidine': 'ceftazidime',
    'cefaziclime': 'ceftazidime',
    'cefipime': 'cefepime',
    'coamoxiclav': 'co-amoxiclav',
    'amoxiclav': 'co-amoxiclav',
    'clarthromycin': 'clarithromycin',
    'doxycyclin': 'doxycycline',
    'levefloxacin': 'levofloxacin',
    'menopem': 'meropenem',
    'cefoparazone+sulbactam': 'cefoperazone+sulbactam',
    'amoxicillin+flucoxiacillin': 'amoxicillin+flucloxacillin',
    'amoxicillin+flucoxacillin': 'amoxicillin+flucloxacillin',
    'amoxicillin+flucloaxcin': 'amoxicillin+flucloxacillin',
    'amoxicillin+flucloxiacillin': 'amoxicillin+flucloxacillin',
    'pipercillin+tazobactam': 'piperacillin+tazobactam',
}

df_clean['Name of Drug'] = df_clean['Name of Drug'].str.strip().str.lower()
df_clean['Name of Drug'] = df_clean['Name of Drug'].replace(drug_name_fixes)

print("Unique drug count after cleanup:", df_clean['Name of Drug'].nunique())
print(df_clean['Name of Drug'].value_counts())

final_fixes = {
    'cifran': 'ciprofloxacin',
    'dazolic': 'metronidazole',
    'pen v': 'phenoxymethylpenicillin',
    'septrin': 'co-trimoxazole',
    'mirox': 'unknown/needs review',
}
df_clean['Name of Drug'] = df_clean['Name of Drug'].replace(final_fixes)

# Remove non-antibiotic entries that don't belong in an AWaRe classification
non_antibiotics = ['pentoxyfylline', 'pentoxifylline']
df_clean = df_clean[~df_clean['Name of Drug'].isin(non_antibiotics)].copy()

print("Final unique drug count:", df_clean['Name of Drug'].nunique())
print(df_clean['Name of Drug'].value_counts())
print("Final row count:", df_clean.shape)

aware_classification = {
    'ceftriaxone': 'Watch',
    'co-amoxiclav': 'Access',
    'metronidazole': 'Access',
    'cefixime': 'Watch',
    'co-trimoxazole': 'Access',
    'clarithromycin': 'Watch',
    'amoxicillin+flucloxacillin': 'Access',
    'levofloxacin': 'Watch',
    'ceftazidime': 'Watch',
    'cefepime': 'Watch',
    'clindamycin': 'Access',
    'ciprofloxacin': 'Watch',
    'rifaximin': 'Unclassified',       # niche drug, not in core WHO AWaRe list
    'meropenem': 'Watch',
    'amikacin': 'Access',
    'cefoperazone': 'Watch',
    'azithromycin': 'Watch',
    'gentamicin': 'Access',
    'phenoxymethylpenicillin': 'Access',
    'rifampicin': 'Watch',
    'cefoperazone+sulbactam': 'Watch',
    'unknown/needs review': 'Unclassified',
    'amoxicillin': 'Access',
    'streptomycin': 'Watch',           # ambiguous: Access for TB use, Watch otherwise
    'ofloxacin': 'Watch',
    'norfloxacin': 'Watch',
    'linezolid': 'Reserve',
    'ceftriaxone+sulbactam': 'Watch',
    'flucloxacillin': 'Access',
    'imipenem': 'Watch',
    'doxycycline': 'Access',
    'vancomycin': 'Watch',
    'piperacillin+tazobactam': 'Watch',
    'nitrofurantoin': 'Access',
}

df_clean['AWaRe_Category'] = df_clean['Name of Drug'].map(aware_classification)

print(df_clean['AWaRe_Category'].value_counts())
print("\nAny unmapped drugs?")
print(df_clean[df_clean['AWaRe_Category'].isna()]['Name of Drug'].unique())


# Drop rows we can't confidently label
df_model = df_clean[df_clean['AWaRe_Category'] != 'Unclassified'].copy()

# Binary target: 0 = Access (lower resistance risk), 1 = Watch/Reserve (higher risk)
df_model['high_risk_category'] = df_model['AWaRe_Category'].apply(
    lambda x: 0 if x == 'Access' else 1
)

print(df_model['high_risk_category'].value_counts())
print("Rows available for modeling:", df_model.shape[0])

# Fix the mg/g unit-mixing issue in Dosage: anything above 20g is almost
# certainly entered in milligrams, not grams (no oral/IV antibiotic dose
# is realistically 150-960 grams). Convert those back to grams.
df_model['Dosage_gram_fixed'] = df_model['Dosage (gram)'].apply(
    lambda x: x / 1000 if x > 20 else x
)

print(df_model[['Dosage (gram)', 'Dosage_gram_fixed']].describe())

df_encoded = pd.get_dummies(
    df_model[['Age', 'Gender', 'Route', 'Frequency', 'Duration (days)', 'Dosage_gram_fixed', 'high_risk_category']],
    columns=['Gender', 'Route', 'Frequency'],
    drop_first=True
)

print(df_encoded.columns.tolist())
print(df_encoded.shape)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

X = df_encoded.drop(columns=['high_risk_category'])
y = df_encoded['high_risk_category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
logreg = LogisticRegression(max_iter=1000, random_state=42)
logreg.fit(X_train_scaled, y_train)
logreg_probs = logreg.predict_proba(X_test_scaled)[:, 1]
logreg_preds = logreg.predict(X_test_scaled)

print("LOGISTIC REGRESSION")
print(classification_report(y_test, logreg_preds, target_names=["Access", "Watch/Reserve"]))
print("ROC-AUC:", round(roc_auc_score(y_test, logreg_probs), 3))

# Random Forest
rf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_test)[:, 1]
rf_preds = rf.predict(X_test)

print("\nRANDOM FOREST")
print(classification_report(y_test, rf_preds, target_names=["Access", "Watch/Reserve"]))
print("ROC-AUC:", round(roc_auc_score(y_test, rf_probs), 3))

importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances)

X_honest = df_encoded[['Age', 'Duration (days)', 'Gender_Male']]
y_honest = df_encoded['high_risk_category']

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_honest, y_honest, test_size=0.25, random_state=42, stratify=y_honest
)

rf2 = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf2.fit(X_train2, y_train2)
rf2_preds = rf2.predict(X_test2)
rf2_probs = rf2.predict_proba(X_test2)[:, 1]

print("RANDOM FOREST — patient factors only (no drug-derived leakage)")
print(classification_report(y_test2, rf2_preds, target_names=["Access", "Watch/Reserve"]))
print("ROC-AUC:", round(roc_auc_score(y_test2, rf2_probs), 3))

importances2 = pd.Series(rf2.feature_importances_, index=X_honest.columns).sort_values(ascending=False)
print(importances2)