"I chose a 50% missing-value threshold because once more than half of a feature is missing, most of that column would be filled with imputed values rather than real sensor measurements. Mean imputation also reduces the feature's variance and can weaken its relationship with the target by replacing many different values with the same average. At that point, I felt it was better to remove the feature and let the model learn from sensors with more complete and reliable data."




Started with 590 features → dropped 116 zero-variance → dropped 28 columns with >50% missing → 446 features remaining.


"I wanted the initial preprocessing pipeline to be simple, reproducible, and easy to interpret. Median imputation is robust to outliers and worked well as a consistent baseline across all sensor features. More adaptive strategies could be explored later if there was evidence they improved model performance."


"X_train.median() returns one median value for each feature column, not one value for each row. When fillna() receives that Series, pandas aligns the median values with the dataframe's column names and fills missing values column-by-column. This allows the same training-derived preprocessing to be applied consistently to both the training and test sets without introducing data leakage."

590 → 446 features after dropping zero-variance (116) and >50% missing (28) columns
Stratified 80/20 train/test split, class balance preserved (~93.4%/6.6% in both)
Median imputation, fit on train only, applied to both train and test — verified no leakage
Your justification paragraphs for both the missingness threshold and the imputation strategy choice — paste those into the notes doc now while they're fresh, don't rely on scrolling back through this chat later


# SECOM Process Control — Project Notes

## Dataset
- Source: UCI ML Repository, SECOM dataset (id=179)
- 1567 wafer runs, 590 anonymized sensor features, binary label (-1 = pass, 1 = fail)
- Class balance: 93.36% pass / 6.64% fail (104 fails total) — significant class imbalance

## Phase 1: Data Cleaning & Preprocessing

### Step 1 — Load data
- Raw files (`secom.data`, `secom_labels.data`) are whitespace-delimited, no header row
- Both files are row-aligned with no shared key — joined by row order
- `load_data.py`: `load_secom()` returns (features, labels) as separate dataframes

### Step 2 — Drop uninformative columns
- Dropped 116 zero-variance columns (constant across all rows, zero predictive information)
- Dropped 28 columns with >50% missing values
  - Rationale: "I chose a 50% missing-value threshold because once more than half of
    a feature is missing, most of that column would be filled with imputed values
    rather than real sensor measurements. Mean imputation also reduces the feature's
    variance and can weaken its relationship with the target by replacing many
    different values with the same average. At that point, I felt it was better to
    remove the feature and let the model learn from sensors with more complete and
    reliable data."
- Result: 590 → 446 features
- `clean_data.py`: `clean_features(features)`

### Step 3 — Train/test split
- Stratified 80/20 split (`stratify=y`) to preserve class balance in both sets
- random_state=42 for reproducibility
- Verified: train 93.38%/6.62%, test 93.31%/6.69% — balance preserved as expected
- `split_data.py`

### Step 4 — Missing value imputation
- Median imputation, applied uniformly across all 446 remaining columns
- Rationale: "I wanted the initial preprocessing pipeline to be simple, reproducible,
  and easy to interpret. Median imputation is robust to outliers and worked well as
  a consistent baseline across all sensor features. More adaptive strategies could
  be explored later if there was evidence they improved model performance."
- **Leakage prevention**: median values computed from X_train only, then applied to
  fill both X_train and X_test — test set never influences its own imputation values
- Verified via spot-check: confirmed NaN rows in X_train correctly replaced with the
  exact train-derived median, across a sample column

## Phase 3: Class Imbalance — Baseline Model Results

- Model: Random Forest (n_estimators=200, class_weight='balanced', random_state=42)
- Problem discovered: default 0.5 decision threshold produced 0.00 recall/precision on
  fail class — model never predicted "fail" despite class_weight='balanced', because
  RandomForestClassifier's class weighting affects tree-building, not the final
  hard-prediction threshold
- Diagnostic: PR-AUC = 0.1827 (vs. ~0.066 for random guessing) confirmed the model DID
  learn real signal — the issue was specifically the fixed 0.5 threshold hiding it
- Threshold tuning: analyzed precision-recall curve, selected threshold = 0.215
  - Rationale: "I selected a threshold of approximately 0.215 because it nearly doubled
    recall compared to the higher threshold while maintaining a substantially higher
    precision than more aggressive thresholds such as 0.15. Since missed defective
    wafers are generally more costly than additional inspections in semiconductor
    manufacturing, I intentionally favored recall, but avoided a threshold that
    generated an excessive number of false alarms."
- Results:
  | Model              | Recall (Fail) | Precision (Fail) |
  |---------------------|---------------|-------------------|
  | Default (0.5)        | 0.00          | 0.00              |
  | Tuned (0.215)         | 0.476         | 0.256             |
- Tradeoff noted: pass-class recall dropped 1.00 → 0.90, overall accuracy dropped
  0.93 → 0.87 — accuracy is misleading here since the tuned model is meaningfully
  more useful despite the lower accuracy number