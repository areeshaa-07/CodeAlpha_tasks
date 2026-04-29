# 🩺 Multi‑Disease Prediction App (Heart Disease, Diabetes, Breast Cancer)

## 🧠 Overview

This project builds machine learning models to predict the risk of **Heart Disease**, **Diabetes**, and **Breast Cancer** using patient data. Three separate models are trained on standard medical datasets, evaluated, and deployed in a unified **Streamlit web application**. The app allows users to enter basic health metrics and receive real‑time risk assessments for all three diseases.

## 🎯 Objectives

- Predict the likelihood of heart disease using clinical parameters (age, blood pressure, cholesterol, etc.).
- Predict diabetes risk using glucose, BMI, blood pressure, and age.
- Predict breast cancer risk using only **5 key tumor measurements** (reduced from 30 via feature importance) while maintaining high accuracy.
- Compare four classification algorithms (Logistic Regression, SVM, Random Forest, XGBoost) and select the best for each disease.
- Deploy an interactive, user‑friendly web app for immediate risk assessment.

## 🛠️ Technologies Used

- **Python** – Core programming language
- **Scikit‑learn** – Model training, preprocessing, evaluation
- **XGBoost** – Gradient boosting classifier
- **Pandas / NumPy** – Data manipulation
- **Streamlit** – Web application framework
- **Joblib** – Model serialization (saving/loading `.pkl` files)

## 📂 Datasets

All datasets are sourced from the **UCI Machine Learning Repository**.

| Disease        | Dataset Name                          | # Features | # Samples |
|----------------|---------------------------------------|------------|------------|
| Heart Disease  | Cleveland Heart Disease               | 13         | 303        |
| Diabetes       | Pima Indians Diabetes Database        | 8          | 768        |
| Breast Cancer  | Wisconsin Breast Cancer (Diagnostic)  | 30         | 569        |

## 🔍 Data Processing

### Heart Disease
- Replaced missing values (encoded as `?`) with median values.
- Converted target to binary (0 = no disease, 1 = disease).
- Applied `StandardScaler` to normalize numerical features.

### Diabetes
- Replaced biologically impossible zeros (e.g., glucose = 0) with `NaN`, then imputed using median.
- Standardized all features.

### Breast Cancer
- Used all 30 numerical features (no missing values).
- Split data **before scaling** to avoid data leakage.
- Computed **benign medians** from training set to serve as default values for the hybrid prediction mode.

## 📊 Model Training & Evaluation

Four algorithms were trained and evaluated using **5‑fold cross‑validation** and test set metrics (accuracy, precision, recall, F1, ROC‑AUC).

| Disease        | Best Model              | F1 Score | ROC‑AUC |
|----------------|-------------------------|----------|---------|
| Heart Disease  | Random Forest           | 0.852    | 0.941   |
| Diabetes       | Random Forest           | 0.660    | 0.818   |
| Breast Cancer  | Logistic Regression (30 features) | 0.986    | 0.995   |

**Breast cancer feature reduction** – Random Forest feature importance identified the top 5 features:  
`worst area`, `worst concave points`, `mean concave points`, `worst radius`, `worst perimeter`.  
These 5 inputs are used in the UI, while the remaining 25 features are set to benign medians. This hybrid approach keeps UI simple while preserving high accuracy.

## 🖥️ Streamlit Web Application

An interactive dashboard was built to unify all three predictors.

### Features
- **Single form** – Enter basic vitals (age, sex, BMI, blood pressure, glucose, cholesterol) for heart & diabetes.
- **5 sliders** for breast cancer key measurements.
- **One‑click prediction** – shows all three risks with color‑coded alerts (green = low risk, red = high risk).
- **Progress bars** under each risk metric.

### Run the App Locally

```bash
cd CodeAlpha_DiseasePrediction
pip install -r requirements.txt
streamlit run app.py

OR

double‑click launcher.bat (Windows)