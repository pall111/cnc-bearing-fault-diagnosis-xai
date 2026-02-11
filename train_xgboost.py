import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier

# ==================================================
# 1. LOAD DATA
# ==================================================
data = pd.read_csv("data/processed/bearing_features.csv")

# Separate features and labels
X = data.drop(columns=["Label"])
y = data["Label"]

# ==================================================
# 2. ENCODE LABELS
# ==================================================
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ==================================================
# 3. TRAIN–TEST SPLIT (FIXED & STRATIFIED)
# ==================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# ==================================================
# 4. FEATURE SCALING
# ==================================================
# Important for frequency-domain features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==================================================
# 5. CLASS BALANCING
# ==================================================
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# ==================================================
# 6. XGBOOST MODEL (TUNED, FINAL)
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

# ==================================================
# 7. TRAIN MODEL
# ==================================================
model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

# ==================================================
# 8. EVALUATION
# ==================================================
y_pred = model.predict(X_test)

print("\nCLASSIFICATION REPORT:\n")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))

print("CONFUSION MATRIX:\n")
print(confusion_matrix(y_test, y_pred))

# ==================================================
# 9. FINAL ACCURACY
# ==================================================
accuracy = np.mean(y_pred == y_test)
print(f"\nFinal Accuracy: {accuracy:.4f}")
