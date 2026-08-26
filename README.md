# Antibiotic Resistance-Risk Prediction from Hospital Prescription Data

Predicting WHO **AWaRe** (Access / Watch / Reserve) antibiotic risk category from real hospital prescription records — and catching a data leakage bug along the way.

---

## TL;DR

- Built a classifier to flag whether a prescribed antibiotic falls into a higher resistance-risk (Watch/Reserve) category, using real hospital data
- First model scored a suspicious **99.3% AUC** — investigated, found **data leakage**, rebuilt honestly
- Final, leakage-free model: **69.3% AUC**, with patient **age** as the strongest predictor (non-linear: highest risk in children and the elderly)
- Along the way: cleaned 833 messy real hospital records — fixed 20+ drug name misspellings, corrected a mg/g unit error, removed stray header rows

---

## Why this matters

Antimicrobial resistance (AMR) is a leading global health threat, and the WHO's **AWaRe framework** classifies every antibiotic by resistance risk:

| Category | Meaning |
|---|---|
| **Access** | First-line, lower resistance risk |
| **Watch** | Higher resistance potential — needs monitoring |
| **Reserve** | Last-resort — critical to protect |

Hospitals are increasingly scored on their "Access %" as an antimicrobial stewardship quality indicator. This project asks: **can basic, pre-prescription patient information predict whether a patient is likely to be prescribed a higher-risk antibiotic?**

---

## Dataset

[Hospital Antibiotics Usage](https://www.kaggle.com/datasets/minsithu/hospital-antibiotics-usage) (Kaggle) — 833 real antibiotic prescriptions from a hospital in Myanmar, including patient age, gender, diagnosis, drug name, dosage, route, frequency, and duration.

---

## The data was messy — here's what that actually looked like

Real hospital data rarely arrives clean. This dataset required real cleaning work before it was usable:

| Issue found | Fix applied |
|---|---|
| 2 stray header rows leaked in as data (e.g. literal string `"Age"` as an Age value) | Removed |
| Age, Duration, Dosage stored as text | Converted to numeric |
| 57 raw drug-name strings, many misspelled (`ceftiaxone`, `cefteiaxone`, `cefexime`...) | Consolidated to 34 real drugs |
| Brand names mixed in (`cifran`, `dazolic`, `septrin`, `pen v`) | Mapped to generic names |
| 1 unidentifiable brand (`mirox`) | Excluded rather than guessed |
| 2 non-antibiotic entries (a circulation drug) | Removed as out of scope |
| **Dosage column mixed mg and g** — some values (150–960) were really milligrams, inflating the column mean 6x | Detected via `.describe()` outliers, converted to consistent grams |

See [`clean_data.py`](clean_data.py) for the full, reproducible cleaning pipeline.

---

## Building the target variable

Each of the 34 cleaned drug names was mapped to its WHO AWaRe category. Reserve had only 3 prescriptions — too few to model — so it was merged into a binary **Access vs. Watch/Reserve** target. 14 prescriptions with unclassifiable drugs were excluded.

**Final dataset: 815 prescriptions — 344 Access (42%) / 471 Watch+Reserve (58%)**

---

## The interesting part: catching data leakage

A first model using *all* prescription fields (route, frequency, dosage, age, gender, duration) scored:

```
ROC-AUC: 0.993
```

That's suspiciously close to perfect for a real clinical prediction task — worth distrusting rather than celebrating. Checking feature importances confirmed why:

```
Frequency_TDS        0.39   ← dominant
Dosage_gram_fixed    0.34   ← dominant
Duration (days)      0.08
Age                  0.07
```

**Frequency and dosage together explained 72% of the model's decisions.** Both are near-fixed properties of a specific drug — and the target label was itself derived from the drug. The model wasn't learning clinical risk factors; it was reverse-engineering which drug had already been given.

**Fix:** rebuilt using only genuine *pre-prescription* patient factors — the information a clinician actually has before choosing a drug.

```
ROC-AUC: 0.693   (down from 0.993)
```

A much more modest, but honest and defensible, result.

---
![Leakage comparison and confusion matrix](leakage_and_confusion.png)
## Results (final, leakage-free model)

| Metric | Access | Watch/Reserve |
|---|---|---|
| Precision | 0.62 | 0.66 |
| Recall | 0.43 | 0.81 |
| F1-score | 0.51 | 0.73 |

**ROC-AUC: 0.693**

**Feature importance:**

| Feature | Importance |
|---|---|
| Age | 63.5% |
| Duration (days) | 27.4% |
| Gender | 9.1% |

**Age showed a non-linear (U-shaped) relationship with risk:**

| Age group | Watch/Reserve rate |
|---|---|
| 0–18 | 66.7% |
| 19–40 | 59.9% |
| 41–60 | 52.7% |
| 61–90 | 60.4% |

Children and elderly patients were both prescribed higher-risk antibiotics more often than working-age adults — plausible given these groups are clinically more vulnerable, so clinicians may prescribe more cautiously/aggressively.

![EDA overview](eda_overview.png)

---

## Limitations

- Single hospital, single country (Myanmar) — findings won't generalize without validation elsewhere
- Diagnosis text (264 near-unique free-text values) wasn't used as a feature in this version — a natural next step would be NLP-based grouping into diagnosis categories
- 69% AUC reflects real but limited predictive power — not accurate enough for individual clinical decisions
- Recall is uneven across classes (81% for Watch/Reserve vs. 43% for Access) — the model is more reliable at flagging high-risk cases than confirming low-risk ones

---

## Project structure

```
├── clean_data.py              # loads raw data, cleans it, builds AWaRe labels
├── eda.py                     # exploratory plots
├── train_model.py             # trains + compares leaky vs. honest models
├── cleaned_hospital_data.csv  # output of clean_data.py
├── eda_overview.png           # output of eda.py
└── README.md
```

**To reproduce:**
```bash
py clean_data.py    # produces cleaned_hospital_data.csv
py eda.py            # produces eda_overview.png
py train_model.py    # trains and evaluates both models
```

---

## Skills demonstrated

- Real-world data cleaning: spelling normalization, unit-error detection, malformed-row removal
- Applying a real WHO public health framework (AWaRe) to operational data
- **Diagnosing and correcting data leakage** — recognizing a too-good-to-be-true result, root-causing it, and reporting the honest number instead
- Classification modeling and evaluation (Logistic Regression, Random Forest; precision/recall/ROC-AUC)
- Clear, honest technical communication of both the process and its limitations
