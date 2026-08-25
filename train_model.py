import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

df_model = pd.read_csv('cleaned_hospital_data.csv')
print("Loaded:", df_model.shape)

# --- Encode categorical variables ---
df_encoded = pd.get_dummies(
    df_model[['Age', 'Gender', 'Route', 'Frequency', 'Duration (days)',
              'Dosage_gram_fixed', 'high_risk_category']],
    columns=['Gender', 'Route', 'Frequency'],
    drop_first=True
)

X_all = df_encoded.drop(columns=['high_risk_category'])
y = df_encoded['high_risk_category']

# ============================================================
# MODEL 1: All features (includes drug-derived leakage)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y, test_size=0.25, random_state=42, stratify=y
)

rf_leaky = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf_leaky.fit(X_train, y_train)
leaky_preds = rf_leaky.predict(X_test)
leaky_probs = rf_leaky.predict_proba(X_test)[:, 1]

print("\n" + "="*60)
print("MODEL 1: All features (Route/Frequency/Dosage included)")
print("NOTE: This model has DATA LEAKAGE — see README")
print("="*60)
print(classification_report(y_test, leaky_preds, target_names=["Access", "Watch/Reserve"]))
print("ROC-AUC:", round(roc_auc_score(y_test, leaky_probs), 3))

importances_leaky = pd.Series(rf_leaky.feature_importances_, index=X_all.columns).sort_values(ascending=False)
print(importances_leaky)

# ============================================================
# MODEL 2: Honest model — true pre-prescription patient factors only
# ============================================================
X_honest = df_encoded[['Age', 'Duration (days)', 'Gender_Male']]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_honest, y, test_size=0.25, random_state=42, stratify=y
)

rf_honest = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
rf_honest.fit(X_train2, y_train2)
honest_preds = rf_honest.predict(X_test2)
honest_probs = rf_honest.predict_proba(X_test2)[:, 1]

print("\n" + "="*60)
print("MODEL 2: Honest model — Age, Duration, Gender only")
print("="*60)
print(classification_report(y_test2, honest_preds, target_names=["Access", "Watch/Reserve"]))
print("ROC-AUC:", round(roc_auc_score(y_test2, honest_probs), 3))

importances_honest = pd.Series(rf_honest.feature_importances_, index=X_honest.columns).sort_values(ascending=False)
print(importances_honest)