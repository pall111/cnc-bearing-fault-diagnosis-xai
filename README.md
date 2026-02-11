# CNC Spindle Bearing Fault Diagnosis using XGBoost + Explainable AI (SHAP)

## 📌 Project Overview

This project implements a vibration signal–based fault diagnosis system for CNC spindle bearings using machine learning and Explainable Artificial Intelligence (XAI).

The system performs:

- Time-domain and frequency-domain feature extraction
- Multi-class bearing fault classification
- Health state assessment
- Global model interpretability
- Local per-bearing decision explanation

The objective is to build a reliable, interpretable, and research-grade diagnostic framework suitable for industrial condition monitoring.

---

## ⚙️ Fault Classes

The model classifies vibration signals into:

- Normal
- Inner Race Fault
- Outer Race Fault
- Ball Fault

Dataset used: Case Western Reserve University (CWRU) Bearing Dataset

---

## 📊 Model Performance

- Algorithm: XGBoost (Gradient Boosted Trees)
- Classification Accuracy: ~96%
- Multi-class classification
- Physics-informed feature engineering

---

## 🧠 Explainable AI Implementation

This project integrates two levels of explainability:

### 🔹 1. Global Explainability (Model-Level)

- Mean absolute SHAP feature importance
- Error-specific feature analysis
- Confusion-driven diagnosis
- Identification of dominant vibration characteristics

This explains how the model behaves overall.

---

### 🔹 2. Local Explainability (Per-Bearing)

- SHAP contribution analysis for a selected sample
- Feature-level push toward predicted class
- Positive and negative feature influence

This explains why a specific bearing segment was classified in a particular way.

---

## 📂 Project Structure

```
bearing_project/
│
├── data/
│   ├── raw/              # Place CWRU .mat files here
│   └── processed/        # Generated feature CSV
│
├── feature_extraction.py
├── train_xgboost.py
├── explain_xgboost.py
├── local_xai_shap.py
├── custom_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/pall111/cnc-bearing-fault-diagnosis-xai.git
cd cnc-bearing-fault-diagnosis-xai
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Step-by-Step Execution

### 1️⃣ Extract Features

```bash
python feature_extraction.py
```

### 2️⃣ Train XGBoost Model

```bash
python train_xgboost.py
```

### 3️⃣ Run Global Explainable AI

```bash
python explain_xgboost.py
```

### 4️⃣ Run Local Explainable AI

```bash
python local_xai_shap.py
```

---

## 📊 Dataset

Download the CWRU bearing dataset from:

https://engineering.case.edu/bearingdatacenter

Place the `.mat` files inside:

```
data/raw/
```

Note: Raw dataset files are not included in this repository due to size limitations.

---

## 🔬 Research Contribution

- Physics-informed feature engineering
- High-accuracy multi-class classification
- Combined Global + Local SHAP explainability
- Error-aware diagnostic analysis
- Interpretable health-state modeling

---

## 👩‍💻 Author

Pallavi Pai  
Research Project: Vibration Signal–Based Fault Diagnosis and Health Assessment of CNC Spindle Bearings
