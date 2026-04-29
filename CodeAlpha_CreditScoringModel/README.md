# 💳 Credit Scoring Application

## 🧠 Overview

This project builds a machine learning model to predict an individual's **creditworthiness** (Poor, Standard, Good) based on financial and demographic data. The model is trained on over 100,000 records, evaluated against multiple algorithms, and deployed in a **Streamlit web application**. The app allows users to enter an applicant's details and receive a real‑time credit score, risk category, and a business‑driven final decision (Approve / Manual Review / Decline).

## 🎯 Objectives

- Predict credit score categories using features like income, debt, payment history, and credit behaviour.
- Engineer powerful financial ratios (e.g., Debt‑to‑Income) to improve model performance.
- Reduce the feature set to the **top 10 most important features** while maintaining high accuracy.
- Compare four classification algorithms (Logistic Regression, Decision Tree, Random Forest, XGBoost) and select the best performer.
- Implement a **risk‑adjusted decision layer** that mimics real‑world credit policy.
- Deploy an interactive, user‑friendly web app for instant credit evaluation.

## 🛠️ Technologies Used

- **Python** – Core programming language
- **Scikit‑learn** – Model training, preprocessing, evaluation
- **XGBoost** – Gradient boosting classifier
- **Pandas / NumPy** – Data manipulation
- **Streamlit** – Web application framework
- **Joblib** – Model serialization (saving/loading `.pkl` files)

## 📁 Dataset

- **Source:** [Kaggle – Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) by Rohan Paris.
- **Size:** 100,000 rows, 28 original features.
- **Target:** `Credit_Score` with three classes: **Poor**, **Standard**, **Good**.
- **Features include:** Annual Income, Outstanding Debt, Credit History Age, Number of Delayed Payments, Credit Mix, Payment Behaviour, and more.

## 🔍 Data Processing

- **Missing Values:** Imputed with median (numeric) or mode (categorical).
- **Feature Engineering:**
  - `Debt_to_Income` ratio: `Outstanding_Debt / (Annual_Income + 1)`
  - `Age_Group` bins (18‑30, 31‑40, …) converted to dummy variables.
- **Categorical Encoding:**
  - High‑cardinality columns (e.g., Occupation) were label‑encoded.
  - Low‑cardinality columns (e.g., Credit_Mix) kept as label‑encoded integers after confirming the mode.
- **ID Dropping:** Removed non‑predictive columns (`ID`, `Customer_ID`, `Name`, `SSN`).
- **Scaling:** Applied `StandardScaler` to all features after splitting.

## 📊 Model Training & Evaluation

Four algorithms were trained and evaluated on a 70‑30 stratified split. The top 10 features were selected using **Random Forest feature importance**.

| Model               | Accuracy | ROC‑AUC (One‑vs‑Rest) |
|---------------------|----------|------------------------|
| **XGBoost**         | **72.3%** | **0.866**             |
| Random Forest       | 67.5%    | 0.853                 |
| Decision Tree       | 66.6%    | 0.835                 |
| Logistic Regression | 54.9%    | 0.734                 |

**Top 10 selected features:**  
`Outstanding_Debt`, `Interest_Rate`, `Credit_Mix`, `Delay_from_due_date`, `Debt_to_Income`, `Changed_Credit_Limit`, `Credit_History_Age`, `Num_Credit_Inquiries`, `Num_Credit_Card`, `Monthly_Balance`.

*Feature reduction allowed the app to ask only for the most impactful inputs while keeping performance stable.*

## 🖥️ Streamlit Web Application

An interactive dashboard was built to let users test the model with custom applicant profiles.

### Features

- **Single sidebar form** – Enter all applicant financial and demographic details.
- **Real‑time prediction** – XGBoost class probabilities are computed instantly.
- **Risk‑adjusted decision:**  
  - If P(Poor) ≥ 25% → **Decline**  
  - If P(Poor) ≥ 15% → **Manual Review**  
  - Otherwise → Auto‑approve based on Good / Standard confidence.
- **Credit Score (300‑850)** – Derived from P(Poor) using the Points‑to‑Double‑Odds (PDO) method.
- **Colour‑coded risk assessment** (🔴 High, 🟡 Medium, 🟢 Low).
- **Probability bar chart** and expandable decision logic for full transparency.

### Run the App Locally

```bash
cd CodeAlpha_CreditScoringModel
pip install -r requirements.txt
streamlit run app.py