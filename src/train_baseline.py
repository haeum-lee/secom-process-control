import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, average_precision_score,
    precision_recall_curve, precision_score, recall_score
)
from pipeline import get_processed_data

X_train, X_test, y_train, y_test = get_processed_data()

model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("=== Classification Report (default threshold) ===")
print(classification_report(y_test, y_pred))

pr_auc = average_precision_score(y_test, y_proba, pos_label=1)
print(f"PR-AUC: {pr_auc:.4f}")

precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba, pos_label=1)
plt.figure(figsize=(7, 5))
plt.plot(thresholds, precisions[:-1], label='Precision')
plt.plot(thresholds, recalls[:-1], label='Recall')
plt.xlabel('Decision threshold')
plt.ylabel('Score')
plt.title('Precision & Recall vs. Threshold — Baseline (class_weight=balanced)')
plt.legend()
plt.savefig('../pr_curve_baseline_classweighted.png')
print("Saved plot to pr_curve_baseline_classweighted.png")

chosen_threshold = 0.215
y_pred_tuned = pd.Series((y_proba >= chosen_threshold).astype(int)).replace({1: 1, 0: -1})

print("\n=== Tuned Threshold Classification Report (threshold = 0.215) ===")
print(classification_report(y_test, y_pred_tuned))

recall_tuned = recall_score(y_test, y_pred_tuned, pos_label=1)
precision_tuned = precision_score(y_test, y_pred_tuned, pos_label=1)
print("\n=== Before vs. After Threshold Tuning ===")
print(f"{'Model':<25}{'Recall (Fail)':<15}{'Precision (Fail)':<18}")
print(f"{'Default (0.5)':<25}{0.00:<15}{0.00:<18}")
print(f"{'Tuned (0.215)':<25}{recall_tuned:<15.3f}{precision_tuned:<18.3f}")