
import os
import json
import joblib
import pandas as pd

# Create output folder
os.makedirs("outputs", exist_ok=True)

# 1. Load trained model
model = joblib.load("models/fraud_model.pkl")

# 2. Load prediction threshold
with open("models/config.json", "r") as f:
    threshold = json.load(f)["threshold"]

# 3. Load new transaction data
data = pd.read_csv("new_transactions.csv")

# 4. Remove unnecessary columns
data = data.drop(
    columns=["nameOrig", "nameDest", "isFraud", "isFlaggedFraud"],
    errors="ignore"
)

# 5. Encode transaction types using the same format used for training
model_features = model.feature_names_in_
features = pd.get_dummies(data, columns=["type"], dtype="uint8")
features = features.reindex(columns=model_features, fill_value=0)

# 6. Generate fraud probabilities
probabilities = model.predict_proba(features)[:, 1]

# 7. Classify transactions
predictions = (probabilities >= threshold).astype(int)

# 8. Add results
data["Fraud_Probability"] = probabilities
data["Prediction"] = predictions

data["Status"] = data["Prediction"].map({
    0: "Legitimate",
    1: "Potential Fraud"
})

# 8. Display results
print("\nPAYMENT FRAUD PREDICTION\n")
print(data[["Fraud_Probability", "Status"]].to_string(index=False))

# 9. Save results
data.to_csv("outputs/predictions.csv", index=False)

print("\nPredictions saved to outputs/predictions.csv")
