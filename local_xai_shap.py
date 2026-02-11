import pandas as pd
import numpy as np
import shap
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# ==================================================
# 1. LOAD DATA
# ==================================================
data = pd.read_csv("data/processed/bearing_features.csv")

X = data.drop(columns=["Label"])
y = data["Label"]

# ==================================================
# 2. ENCODE LABELS
# ==================================================
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ==================================================
# 3. TRAIN–TEST SPLIT
# ==================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# ==================================================
# 4. SCALE FEATURES
# ==================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================================
# 5. TRAIN FINAL XGBOOST MODEL
# ==================================================
model = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.1,
    min_child_weight=1,
    objective="multi:softprob",
    eval_metric="mlogloss",
    random_state=42
)
model.fit(X_train_scaled, y_train)

# ==================================================
# 6. SELECT A SPECIFIC BEARING SAMPLE (EXPLICIT INPUT)
# ==================================================
# 🔴 CHANGE THIS INDEX TO EXPLAIN DIFFERENT BEARINGS
sample_idx = 12

sample = X_test_scaled[sample_idx].reshape(1, -1)
true_label = le.inverse_transform([y_test[sample_idx]])[0]
pred_class = model.predict(sample)[0]
pred_label = le.inverse_transform([pred_class])[0]

# ==================================================
# 7. SHAP LOCAL EXPLANATION (VERSION-SAFE)
# ==================================================
explainer = shap.TreeExplainer(model)
shap_local = explainer.shap_values(sample)

# Normalize SHAP output → (features, classes)
if isinstance(shap_local, list):
    # old SHAP: list of (1, features)
    shap_local = np.stack(shap_local, axis=-1)[0]
else:
    # new SHAP: (1, features, classes)
    shap_local = shap_local[0]

# Extract SHAP values for predicted class
local_contrib = shap_local[:, pred_class]

# ==================================================
# 8. FEATURE CONTRIBUTION ANALYSIS
# ==================================================
local_series = pd.Series(
    local_contrib,
    index=X.columns
).sort_values(key=np.abs, ascending=False)

positive_feats = local_series[local_series > 0].head(3)
negative_feats = local_series[local_series < 0].head(3)

# ==================================================
# 9. DATA-DRIVEN LOCAL EXPLANATION
# ==================================================
local_xai = {
    "Sample_Index": int(sample_idx),
    "True_Label": true_label,
    "Predicted_Label": pred_label,
    "Top_Positive_Contributors": positive_feats.to_dict(),
    "Top_Negative_Contributors": negative_feats.to_dict(),
    "Interpretation": (
        f"This bearing segment was classified as {pred_label} primarily due to "
        f"strong positive contributions from {', '.join(positive_feats.index)}. "
        f"Features such as {', '.join(negative_feats.index)} reduced confidence "
        f"towards other fault classes."
    )
}

# ==================================================
# 10. SAVE LOCAL XAI ARTIFACTS
# ==================================================
with open(f"local_xai_sample_{sample_idx}.json", "w") as f:
    json.dump(local_xai, f, indent=4)

with open(f"local_xai_sample_{sample_idx}.md", "w") as f:
    f.write("## Local Explainable AI — Bearing Case Study\n\n")
    for k, v in local_xai.items():
        f.write(f"**{k}**:\n{v}\n\n")

# ==================================================
# 11. OPTIONAL VISUAL (LOCAL WATERFALL)
# ==================================================
shap.waterfall_plot(
    shap.Explanation(
        values=local_contrib,
        base_values=explainer.expected_value[pred_class],
        feature_names=X.columns
    ),
    show=False
)
