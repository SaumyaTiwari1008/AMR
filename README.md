# Predicting Antibiotic Resistance-Risk Category (WHO AWaRe) from Hospital Prescription Data

## Why this project
Antimicrobial stewardship programs use the WHO **AWaRe** framework (Access,
Watch, Reserve) to classify antibiotics by resistance risk, and hospitals are
increasingly evaluated on their "Access %" as a quality indicator. This
project explores whether basic, pre-prescription patient factors are
associated with a hospital's use of higher-resistance-risk (Watch/Reserve)
antibiotics, using real hospital prescription data.

## Data
Source: [Hospital Antibiotics Usage dataset](https://www.kaggle.com/datasets/minsithu/hospital-antibiotics-usage)
(Kaggle), 833 real antibiotic prescriptions from a hospital in Myanmar, with
patient age, gender, diagnosis, drug name, dosage, route, frequency, and
duration.

## Data cleaning (a significant part of this project)
Real hospital data required substantial cleaning before analysis:
- **2 stray header rows** had been pulled in as data rows (e.g. the literal
  string "Age" appearing as a value in the Age column) and were removed
- **Age, Duration, and Dosage** were stored as text and converted to numeric
- **~20 drug name spelling variants** were consolidated (e.g. `ceftiaxone`,
  `cefteiaxone` → `ceftriaxone`), reducing 57 raw drug-name strings to 34
  real, distinct drugs
- **Brand names** (`cifran`, `dazolic`, `septrin`, `pen v`) were mapped to
  their generic ingredient names; one brand (`mirox`) could not be confidently
  identified and was excluded rather than guessed
- **2 non-antibiotic entries** (`pentoxifylline`, a circulation drug) were
  removed as out of scope
- **A unit-mixing error in Dosage** was identified and corrected: a subset of
  values (150–960) were in milligrams rather than grams as labeled, inflating
  the column's mean by ~6x; these were converted to grams for consistency

## Building the target variable
Each of the 34 cleaned drug names was mapped to its WHO AWaRe category
(Access / Watch / Reserve). Reserve had only 3 prescriptions — too few to
model reliably — so it was merged with Watch into a single **"high-risk"**
label. 14 prescriptions using drugs that could not be confidently classified
were excluded. Final modeling dataset: **815 prescriptions**, target split
344 Access (42%) / 471 Watch+Reserve (58%).

## Method and a key finding: data leakage
An initial Random Forest model using all available prescription fields
(route, frequency, dosage, age, gender, duration) achieved a **99.3% ROC-AUC**
— suspiciously high for a real-world clinical prediction task. Investigating
feature importances showed **Frequency (TDS) and Dosage accounted for 72%**
of the model's predictive power. This is **data leakage**: dosing frequency
and dosage amount are near-fixed properties of a specific drug, and the
target variable was itself derived from the drug name — so the model was
effectively re-deriving the drug identity rather than learning a genuine
predictive relationship from independent patient factors.

The model was rebuilt using only genuine **pre-prescription** patient
factors — age, gender, and treatment duration — fields a clinician would
have before deciding which drug to prescribe. This "honest" model achieved a
more modest but credible **69.3% ROC-AUC**.

## Key results (honest model)
- **Age was the dominant predictor** (63.5% feature importance), followed by
  treatment duration (27.4%) and gender (9.1%)
- The age relationship was **non-linear (U-shaped)**: pediatric (0–18) and
  elderly (61–90) patients had the highest rates of Watch/Reserve
  prescriptions (~65–67%), compared to working-age adults 41–60 (~53%) —
  consistent with more cautious/aggressive prescribing in clinically
  vulnerable age groups
- Recall was notably higher for Watch/Reserve (81%) than for Access (43%),
  meaning the model is biased toward predicting higher-risk categories and
  should not be read as equally reliable across both classes

## Limitations
- Single-hospital dataset (Myanmar, 2019–2020 data entry dates); findings
  are not generalizable to other settings without validation
- Diagnosis/indication text was not used as a model feature in this version,
  despite likely being clinically relevant, since the free-text field had
  264 near-unique values requiring further NLP-based grouping (a natural
  next step)
- The "honest" model's ~69% AUC indicates real but limited predictive power;
  it is not accurate enough for individual clinical decisions and would need
  much more work (and clinical input) before any real-world use
- One drug (`mirox`) and 14 prescriptions using rarely documented drugs
  (e.g. rifaximin) were excluded from modeling due to classification
  uncertainty, rather than guessed

## Files
```
clean_data.py              - loads raw Kaggle CSV, cleans and classifies data,
                              saves cleaned_hospital_data.csv
eda.py                      - exploratory plots (drug frequency, AWaRe
                              distribution, age patterns)
train_model.py               - trains and compares the leaky vs. honest models
cleaned_hospital_data.csv   - cleaned, modeling-ready dataset
eda_overview.png            - exploratory visualizations
```

## How this maps to M&E skills
- Real-world data cleaning and quality-issue detection (unit errors, spelling
  inconsistencies, stray header rows) — the majority of actual M&E data work
- Recognizing and correcting data leakage — a core methodological integrity
  skill, directly relevant to program evaluation credibility
- Applying a real WHO stewardship framework (AWaRe) to operational hospital
  data
- Transparent reporting of a weaker, honest result over an inflated,
  misleading one — a core M&E ethics practice
