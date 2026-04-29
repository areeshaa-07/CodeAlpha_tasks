"""
Credit Scoring Application
-------------------------
A Streamlit web app that predicts an individual's creditworthiness
based on financial and demographic inputs. It uses a trained XGBoost
model with business‑driven decision rules.
"""

import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="Credit Scoring App",
    page_icon="💳",
    layout="wide"
)

# ------------------------------
# Load Model (Cached for performance)
# ------------------------------
@st.cache_resource
def load_model():
    """Load the trained model package."""
    return joblib.load('credit_score_model.pkl')

model_pkg = load_model()


# ------------------------------
# Business Decision Function
# ------------------------------
def credit_decision_with_review(probabilities,
                                poor_threshold=0.15,
                                standard_threshold=0.30,
                                good_threshold=0.70):
    """
    Business‑driven credit decision using the model's class probabilities.
    probabilities: [P(Poor), P(Standard), P(Good)] in that exact order.
    Returns a dict with: decision, risk_category, confidence, reason.
    """
    p_poor, p_standard, p_good = probabilities

    # --- Rule 1: Elevated Poor risk → Manual Review or Decline ---
    if p_poor >= 0.25:          # 25% chance of being high-risk
        return {
            'decision': 'Decline',
            'risk_category': 'Poor',
            'confidence': p_poor,
            'reason': f'High default risk: P(Poor) = {p_poor:.1%}. Recommend decline.'
        }
    if p_poor >= 0.15:          # 15‑25% → review
        return {
            'decision': 'Manual Review',
            'risk_category': 'Uncertain',
            'confidence': p_poor,
            'reason': f'Borderline risk: P(Poor) = {p_poor:.1%}. Human evaluation required.'
        }

    # --- Rule 2: Strong Good with minimal Poor risk → Approve ---
    if p_good >= good_threshold and p_poor < 0.05:
        return {
            'decision': 'Approve',
            'risk_category': 'Good',
            'confidence': p_good,
            'reason': f'Strong Good signal ({p_good:.1%}) with very low default chance.'
        }

    # --- Rule 3: Good but some Poor risk → Manual Review ---
    if p_good >= 0.50 and p_poor < 0.15:
        return {
            'decision': 'Manual Review',
            'risk_category': 'Good (with Poor concern)',
            'confidence': p_good,
            'reason': f'Good probability ({p_good:.1%}) but P(Poor) = {p_poor:.1%} needs review.'
        }

    # --- Rule 4: Strong Standard → Approve ---
    if p_standard >= standard_threshold and p_poor < 0.10:
        return {
            'decision': 'Approve',
            'risk_category': 'Standard',
            'confidence': p_standard,
            'reason': f'Clearly Standard applicant ({p_standard:.1%}) with acceptable Poor risk.'
        }

    # --- Rule 5: Catch‑all → Manual Review ---
    return {
        'decision': 'Manual Review',
        'risk_category': 'Uncertain',
        'confidence': max(p_poor, p_standard, p_good),
        'reason': 'Probabilities do not match any automatic rule. Review required.'
    }


# ------------------------------
# Preprocessing Function
# ------------------------------
def preprocess_input(input_dict, model_pkg):
    """
    Transform raw input into the exact feature set expected by the model.
    Uses saved label encoders and one-hot info from training.
    """
    input_df = pd.DataFrame([input_dict])

    # A. Label Encoding for high-cardinality categoricals
    for col, encoder in model_pkg['label_encoders'].items():
        if col in input_df.columns:
            input_df[col] = input_df[col].astype(str)
            try:
                input_df[col] = encoder.transform(input_df[col])
            except ValueError:
                input_df[col] = 0

    # B. One-Hot Encoding for low-cardinality categoricals
    for col, info in model_pkg['onehot_info'].items():
        if col in input_df.columns:
            val = str(input_df[col].iloc[0])
            for cat in info['categories']:
                dummy_name = f"{info['prefix']}_{cat}"
                input_df[dummy_name] = 1 if val == cat else 0
            input_df.drop(col, axis=1, inplace=True)

    # C. Feature Engineering (must match training)
    if 'Outstanding_Debt' in input_df.columns and 'Annual_Income' in input_df.columns:
        input_df['Debt_to_Income'] = input_df['Outstanding_Debt'] / (input_df['Annual_Income'] + 1)

    if 'Age' in input_df.columns:
        input_df['Age_Group'] = pd.cut(
            input_df['Age'],
            bins=[0, 30, 40, 50, 60, 100],
            labels=['18-30', '31-40', '41-50', '51-60', '60+']
        )
        age_dummies = pd.get_dummies(input_df['Age_Group'], prefix='Age_Group', drop_first=True)
        input_df = pd.concat([input_df, age_dummies], axis=1)
        input_df.drop('Age_Group', axis=1, inplace=True)

    # D. Drop ID columns (if any)
    id_cols = ['ID', 'Customer_ID', 'Name', 'SSN']
    input_df.drop([c for c in id_cols if c in input_df.columns], axis=1, inplace=True)

    # E. Add missing columns and order exactly as training
    for col in model_pkg['all_feature_names']:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model_pkg['all_feature_names']]

    # F. Scale and select top features
    input_scaled = model_pkg['scaler'].transform(input_df)
    input_selected = input_scaled[:, model_pkg['feature_indices']]

    return input_selected


# ------------------------------
# Score Calculation
# ------------------------------
def probability_to_credit_score(prob_default, base_score=600, pdo=30, odds=50):
    """
    Convert probability of default (Poor) to a FICO-like credit score (300-850).
    """
    prob_good = 1 - prob_default
    prob_bad = prob_default

    if prob_bad == 0:
        prob_bad = 0.0001
    if prob_good == 0:
        prob_good = 0.0001

    odds_current = prob_good / prob_bad
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(odds)

    score = offset + factor * np.log(odds_current)
    return max(300, min(850, int(round(score))))


# ------------------------------
# Sidebar - User Inputs
# ------------------------------
st.sidebar.header("📋 Applicant Information")
st.sidebar.markdown("Enter the financial and personal details below:")

with st.sidebar.form("input_form"):
    # Personal Information
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    occupation = st.selectbox("Occupation", ["Other", "Accountant", "Architect", "Developer", "Doctor",
                                             "Engineer", "Lawyer", "Manager", "Musician", "Scientist",
                                             "Teacher", "Writer"])

    # Financial Information
    annual_income = st.number_input("Annual Income ($)", min_value=0, value=60000, step=1000)
    monthly_salary = st.number_input("Monthly Inhand Salary ($)", min_value=0, value=5000, step=100)
    outstanding_debt = st.number_input("Outstanding Debt ($)", min_value=0, value=15000, step=500)
    credit_limit = st.number_input("Credit Limit ($)", min_value=0, value=20000, step=1000)
    monthly_balance = st.number_input("Monthly Balance ($)", min_value=0, value=1500, step=100)
    total_emi = st.number_input("Total EMI per Month ($)", min_value=0, value=50, step=10)
    amount_invested = st.number_input("Amount Invested Monthly ($)", min_value=0, value=100, step=50)

    # Credit History
    credit_history_age = st.number_input("Credit History Age (months)", min_value=0, value=120, step=12)
    num_bank_accounts = st.number_input("Number of Bank Accounts", min_value=0, value=2, step=1)
    num_credit_cards = st.number_input("Number of Credit Cards", min_value=0, value=3, step=1)
    num_of_loan = st.number_input("Number of Loans", min_value=0, value=1, step=1)
    interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=7.5, step=0.1)

    # Payment Behavior
    num_delayed_payment = st.number_input("Number of Delayed Payments", min_value=0, value=0, step=1)
    delay_from_due_date = st.number_input("Avg Days Delayed", min_value=0, value=0, step=1)
    num_credit_inquiries = st.number_input("Number of Credit Inquiries", min_value=0, value=2, step=1)
    credit_utilization = st.number_input("Credit Utilization Ratio", min_value=0.0, value=30.5, step=0.5)
    changed_credit_limit = st.number_input("Changed Credit Limit (%)", min_value=0.0, value=5.0, step=0.5)

    credit_mix = st.selectbox("Credit Mix", ["Good", "Standard", "Bad"])
    payment_min_amount = st.selectbox("Payment of Min Amount", ["Yes", "No", "NM"])
    payment_behaviour = st.selectbox("Payment Behaviour",
                                     ["High_spent_Small_value_payments",
                                      "Low_spent_Large_value_payments",
                                      "High_spent_Large_value_payments",
                                      "Low_spent_Small_value_payments"])
    type_of_loan = st.selectbox("Type of Loan", ["Auto Loan", "Mortgage", "Personal Loan",
                                                 "Student Loan", "Not Specified"])

    submitted = st.form_submit_button("Predict Credit Score")

# ------------------------------
# Main Panel - Results Display
# ------------------------------
st.title("💳 Credit Scoring Application")
st.markdown("Predict an individual's creditworthiness based on financial history.")

if submitted:
    # Build input dictionary from form data
    input_data = {
        'Age': age,
        'Occupation': occupation,
        'Annual_Income': annual_income,
        'Monthly_Inhand_Salary': monthly_salary,
        'Outstanding_Debt': outstanding_debt,
        'Credit_Limit': credit_limit,
        'Monthly_Balance': monthly_balance,
        'Total_EMI_per_month': total_emi,
        'Amount_invested_monthly': amount_invested,
        'Credit_History_Age': credit_history_age,
        'Num_Bank_Accounts': num_bank_accounts,
        'Num_Credit_Card': num_credit_cards,
        'Num_of_Loan': num_of_loan,
        'Interest_Rate': interest_rate,
        'Num_of_Delayed_Payment': num_delayed_payment,
        'Delay_from_due_date': delay_from_due_date,
        'Num_Credit_Inquiries': num_credit_inquiries,
        'Credit_Utilization_Ratio': credit_utilization,
        'Changed_Credit_Limit': changed_credit_limit,
        'Credit_Mix': credit_mix,
        'Payment_of_Min_Amount': payment_min_amount,
        'Payment_Behaviour': payment_behaviour,
        'Type_of_Loan': type_of_loan,
    }

    with st.spinner("Analyzing credit profile..."):
        processed_input = preprocess_input(input_data, model_pkg)
        probabilities = model_pkg['model'].predict_proba(processed_input)[0]

    # Probabilities order assumption: [Poor, Standard, Good]
    p_poor, p_standard, p_good = probabilities

    # Apply business decision
    decision = credit_decision_with_review(probabilities,
                                           poor_threshold=0.15,
                                           standard_threshold=0.30,
                                           good_threshold=0.70)

    # Credit score based on P(Poor)
    credit_score = probability_to_credit_score(p_poor)
    

    # Risk assessment & recommendation aligned with decision
    if decision['decision'] == 'Approve':
        risk_level = "🟢 Low Risk"
        recommendation = "Proceed with standard loan offer."
    elif decision['decision'] == 'Manual Review':
        risk_level = "🟡 Medium Risk"
        recommendation = "Request additional documents and manually evaluate."
    else:  # Decline
        risk_level = "🔴 High Risk"
        recommendation = "Decline application or require significant collateral."

    # --- Display results ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Final Decision", decision['decision'])
    with col2:
        st.metric("Credit Score (300‑850)", credit_score)
    with col3:
        st.metric("Risk Assessment", risk_level)

    st.markdown("---")
    st.subheader("📊 Probability Breakdown")
    prob_df = pd.DataFrame({
        'Category': ['Poor', 'Standard', 'Good'],
        'Probability': [p_poor, p_standard, p_good]
    })
    st.bar_chart(prob_df.set_index('Category'))

    st.subheader("💡 Recommendation")
    st.info(recommendation)

    with st.expander("View Decision Logic"):
        st.write(f"**Reason:** {decision['reason']}")
        st.caption("Rules: P(Poor) ≥ 25% → Decline, ≥ 15% → Review, else evaluate Standard/Good.")

else:
    st.info("👈 Please fill in the applicant details in the sidebar and click 'Predict Credit Score'.")

st.markdown("---")
st.caption("Credit Scoring Model - Internship Project | Built with Streamlit")