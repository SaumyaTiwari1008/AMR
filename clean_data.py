import pandas as pd

# --- Load raw data ---
df = pd.read_csv('Hospital Dataset.csv')

# --- Remove stray header rows that got pulled in as data ---
junk_values = ['Age', 'Duration', 'Duration (days)', 'Sex', 'Route',
               'Freq', 'Frequency', 'Drugs', 'Name of Drug',
               'Dosage', 'Dosage (gram)']
df_clean = df[~df.isin(junk_values).any(axis=1)].copy()

# --- Convert numeric-looking columns from text to actual numbers ---
df_clean['Age'] = pd.to_numeric(df_clean['Age'], errors='coerce')
df_clean['Duration (days)'] = pd.to_numeric(df_clean['Duration (days)'], errors='coerce')
df_clean['Dosage (gram)'] = pd.to_numeric(df_clean['Dosage (gram)'], errors='coerce')

# --- Fix drug name spelling variants ---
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

# --- Fix remaining brand names / edge cases ---
final_fixes = {
    'cifran': 'ciprofloxacin',
    'dazolic': 'metronidazole',
    'pen v': 'phenoxymethylpenicillin',
    'septrin': 'co-trimoxazole',
    'mirox': 'unknown/needs review',
}
df_clean['Name of Drug'] = df_clean['Name of Drug'].replace(final_fixes)

# --- Remove non-antibiotic entries ---
non_antibiotics = ['pentoxyfylline', 'pentoxifylline']
df_clean = df_clean[~df_clean['Name of Drug'].isin(non_antibiotics)].copy()

# --- Fix mg/g unit-mixing in Dosage ---
df_clean['Dosage_gram_fixed'] = df_clean['Dosage (gram)'].apply(
    lambda x: x / 1000 if x > 20 else x
)

# --- WHO AWaRe classification ---
aware_classification = {
    'ceftriaxone': 'Watch', 'co-amoxiclav': 'Access', 'metronidazole': 'Access',
    'cefixime': 'Watch', 'co-trimoxazole': 'Access', 'clarithromycin': 'Watch',
    'amoxicillin+flucloxacillin': 'Access', 'levofloxacin': 'Watch',
    'ceftazidime': 'Watch', 'cefepime': 'Watch', 'clindamycin': 'Access',
    'ciprofloxacin': 'Watch', 'rifaximin': 'Unclassified', 'meropenem': 'Watch',
    'amikacin': 'Access', 'cefoperazone': 'Watch', 'azithromycin': 'Watch',
    'gentamicin': 'Access', 'phenoxymethylpenicillin': 'Access', 'rifampicin': 'Watch',
    'cefoperazone+sulbactam': 'Watch', 'unknown/needs review': 'Unclassified',
    'amoxicillin': 'Access', 'streptomycin': 'Watch', 'ofloxacin': 'Watch',
    'norfloxacin': 'Watch', 'linezolid': 'Reserve', 'ceftriaxone+sulbactam': 'Watch',
    'flucloxacillin': 'Access', 'imipenem': 'Watch', 'doxycycline': 'Access',
    'vancomycin': 'Watch', 'piperacillin+tazobactam': 'Watch', 'nitrofurantoin': 'Access',
}
df_clean['AWaRe_Category'] = df_clean['Name of Drug'].map(aware_classification)

# --- Build final modeling dataset ---
df_model = df_clean[df_clean['AWaRe_Category'] != 'Unclassified'].copy()
df_model['high_risk_category'] = df_model['AWaRe_Category'].apply(
    lambda x: 0 if x == 'Access' else 1
)

# --- Save cleaned dataset for use in other scripts ---
df_model.to_csv('cleaned_hospital_data.csv', index=False)
print("Saved cleaned_hospital_data.csv —", df_model.shape)
print(df_model['AWaRe_Category'].value_counts())