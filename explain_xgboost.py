import pandas as pd
import numpy as np
import shap
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix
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
# 6. SHAP EXPLAINER (VERSION-SAFE)
# ==================================================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# ---- CRITICAL FIX: normalize SHAP output shape ----
# Final desired shape: (n_samples, n_features, n_classes)

if isinstance(shap_values, list):
    # Old SHAP: list of (samples, features)
    shap_array = np.stack(shap_values, axis=-1)
else:
    # New SHAP: already (samples, features, classes)
    shap_array = shap_values

n_samples, n_features, n_classes = shap_array.shape

# ==================================================
# 7. GLOBAL FEATURE IMPORTANCE (CORRECT)
# ==================================================
global_shap = np.mean(np.abs(shap_array), axis=(0, 2))

feature_importance = pd.Series(
    global_shap, index=X.columns
).sort_values(ascending=False)

# ==================================================
# 8. ERROR & CORRECT PREDICTION ANALYSIS
# ==================================================
y_pred = model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)
labels = le.classes_

mis_idx = np.where(y_pred != y_test)[0]
correct_idx = np.where(y_pred == y_test)[0]

error_shap = (
    np.mean(np.abs(shap_array[mis_idx]), axis=(0, 2))
    if len(mis_idx) > 0 else np.zeros(n_features)
)

correct_shap = (
    np.mean(np.abs(shap_array[correct_idx]), axis=(0, 2))
    if len(correct_idx) > 0 else np.zeros(n_features)
)

error_features = pd.Series(
    error_shap, index=X.columns
).sort_values(ascending=False)

correct_features = pd.Series(
    correct_shap, index=X.columns
).sort_values(ascending=False)

# ==================================================
# 9. CONFUSION DIAGNOSIS
# ==================================================
confusions = []
for i in range(len(labels)):
    for j in range(len(labels)):
        if i != j and cm[i, j] > 0:
            confusions.append((labels[i], labels[j], int(cm[i, j])))

# ==================================================
# 10. DATA-DRIVEN TEXTUAL EXPLAINABILITY
# ==================================================
xai_report = {}

top_feats = feature_importance.head(3).index.tolist()
xai_report["Global_Model_Behavior"] = (
    f"The model relies most strongly on {top_feats[0]}, {top_feats[1]}, "
    f"and {top_feats[2]}. This indicates dominant impulsive and "
    f"frequency-domain characteristics governing bearing fault decisions."
)

xai_report["Correct_Prediction_Drivers"] = (
    f"Correct predictions are mainly driven by "
    f"{correct_features.index[0]} and {correct_features.index[1]}, "
    f"indicating stable and reliable feature contributions."
)

xai_report["Error_Diagnosis"] = (
    f"Misclassifications are primarily influenced by "
    f"{error_features.index[0]} and {error_features.index[1]}, "
    f"suggesting overlapping feature influence in difficult cases."
)

if confusions:
    main_conf = max(confusions, key=lambda x: x[2])
    xai_report["Confusion_Pattern"] = (
        f"The most frequent confusion occurs between {main_conf[0]} and "
        f"{main_conf[1]} ({main_conf[2]} samples), reflecting similarity "
        f"in their vibration signatures."
    )

xai_report["Improvement_Suggestions"] = (
    "Explainable AI indicates that further improvements may be achieved "
    "by incorporating envelope spectrum features, fault characteristic "
    "frequency ratios, or load-specific modeling strategies."
)

# ==================================================
# 11. SAVE EXPLAINABILITY ARTIFACTS
# ==================================================
with open("xai_report.md", "w") as f:
    for section, text in xai_report.items():
        f.write(f"## {section.replace('_',' ')}\n{text}\n\n")

with open("xai_report.json", "w") as f:
    json.dump(xai_report, f, indent=4)

# ==================================================
# 12. OPTIONAL VISUAL SUMMARY
# ==================================================
shap.summary_plot(
    shap_array,
    X_test_scaled,
    feature_names=X.columns,
    show=False
)
