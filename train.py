
import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 1. Load dataset
print("Loading PaySim dataset...")

df = pd.read_csv(
    "cleaned_data.csv"
)

# 3. Select features and target
X = df.drop(columns=["isFraud", "isFlaggedFraud"])
X = pd.get_dummies(X, columns=["type"], dtype=np.uint8)
y = df["isFraud"]

# 4. Chronological train-test split
# Use earlier steps for training and later steps for testing
split_step = df["step"].quantile(0.8)

train_mask = df["step"] <= split_step
test_mask = df["step"] > split_step

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Train or test split contains only one class. "
        "Check the step split."
    )

# 5. Train Random Forest
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 6. Predictions
y_probability = model.predict_proba(X_test)[:, 1]

# Initial threshold
threshold = 0.5
y_pred = (y_probability >= threshold).astype(int)

# 7. Evaluation
print("\nMODEL EVALUATION")

print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_probability))
print("PR-AUC:", average_precision_score(y_test, y_probability))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("PaySim Fraud Detection  ")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.close()

# 9. Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

importance.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# 10. Save model and threshold
joblib.dump(model, "models/fraud_model.pkl")

with open("models/config.json", "w") as f:
    json.dump({"threshold": threshold}, f)

print("\nModel saved successfully!")
print("Evaluation files saved in outputs/")
