import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Employee Churn Predictor", layout="wide")

st.title("💼 Employee Churn Prediction System")
st.markdown("### Predict employee churn & get intelligent HR recommendations")

def resolve_path(relative_path):
    p1 = os.path.join(os.getcwd(), relative_path)
    if os.path.exists(p1): return p1
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", relative_path)
    if os.path.exists(p2): return p2
    p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)
    if os.path.exists(p3): return p3
    return p1

try:
    image_path = resolve_path(os.path.join("assets", "churn_image.png"))
    st.image(image_path, width=400)
except Exception:
    pass

# =========================
# LOAD PRE-TRAINED ARTIFACTS
# =========================
def load_artifacts():
    model_path = resolve_path(os.path.join("models", "churn_artifacts.pkl"))
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

artifacts = load_artifacts()

if not artifacts:
    st.error("Model artifacts not found. Please run `training/train_churn.py` first.")
    st.stop()

model = artifacts['model']
feature_columns = artifacts['feature_columns']
medians = artifacts['medians']

def get_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = get_explainer(model)

# =========================
# RECOMMENDATION ENGINE
# =========================
def get_dynamic_recommendation(shap_values, feature_names, prediction, prob):
    suggestions = []
    
    if prob > 0.7:
        risk = "🚨 High Risk"
    elif prob > 0.4:
        risk = "⚠️ Medium Risk"
    else:
        risk = "✅ Low Risk"
    
    shap_dict = {feat: val for feat, val in zip(feature_names, shap_values)}
    
    if prediction == 1:
        sorted_factors = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)[:3]
        
        for factor, val in sorted_factors:
            if val > 0:
                if 'Income' in factor:
                    suggestions.append(f"Consider adjusting {factor} to be more competitive.")
                elif 'OverTime' in factor:
                    suggestions.append("Reduce required overtime to prevent burnout.")
                elif 'Satisfaction' in factor or 'Balance' in factor:
                    suggestions.append(f"Initiate HR discussions to improve {factor}.")
                elif 'Years' in factor:
                    suggestions.append(f"Review career progression timeline regarding {factor}.")
                else:
                    suggestions.append(f"Address issues related to {factor}.")
        
        status = "⚠️ Employee likely to leave"
    else:
        sorted_factors = sorted(shap_dict.items(), key=lambda x: x[1])[:3]
        
        for factor, val in sorted_factors:
            if val < 0:
                suggestions.append(f"Maintain positive engagement regarding {factor}.")
        
        status = "✅ Employee likely to stay"
        
    if not suggestions:
        suggestions.append("Conduct a general feedback session.")
        
    return risk, status, suggestions

# =========================
# UI LAYOUT
# =========================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Step 1: Employee Details 📋")
    
    age = st.slider("Age", 18, 60, 30, help="The age of the employee.")
    income = st.number_input("Monthly Income ($)", 1000, 100000, 5000, help="The employee's monthly salary before taxes.")
    years = st.slider("Years at Company", 0, 40, 5, help="How long the employee has been with the organization.")
    job_sat = st.slider("Job Satisfaction", 1, 4, 3, help="1 = Very Dissatisfied, 4 = Very Satisfied")
    wlb = st.slider("Work-Life Balance", 1, 4, 3, help="1 = Poor Balance, 4 = Excellent Balance")

with col2:
    st.subheader("Step 2: Work Metrics ⚙️")
    
    performance = st.slider("Performance Rating", 1, 4, 3, help="1 = Low Performance, 4 = Outstanding")
    overtime = st.selectbox("Overtime", ["No", "Yes"], help="Does the employee frequently work overtime?")

# =========================
# PREPARE INPUT
# =========================
input_dict = {col: medians.get(col, 0) for col in feature_columns}

input_dict.update({
    'Age': age,
    'MonthlyIncome': income,
    'YearsAtCompany': years,
    'JobSatisfaction': job_sat,
    'WorkLifeBalance': wlb,
    'PerformanceRating': performance
})

if 'OverTime_Yes' in input_dict:
    input_dict['OverTime_Yes'] = 1 if overtime == "Yes" else 0

input_df = pd.DataFrame([input_dict])
input_df = input_df[feature_columns]

# =========================
# PREDICT BUTTON
# =========================
if st.button("🚀 Predict Churn"):
    
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    
    shap_values = explainer.shap_values(input_df)
    
    risk, status, suggestions = get_dynamic_recommendation(shap_values[0], feature_columns, pred, prob)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    col1.metric("Prediction", "Leave" if pred else "Stay")
    col2.metric("Probability", f"{prob:.2f}")
    col3.metric("Risk Level", risk)
    
    st.progress(int(prob * 100))
    
    st.subheader("🧠 Dynamic HR Recommendations")
    st.write(status)
    
    for s in suggestions:
        st.markdown(f"- {s}")
    
    st.subheader("📊 Why did the AI make this decision?")
    st.info("The waterfall chart below explains the specific reasons for this employee's risk score. Red pushes risk up (Leave), Blue pushes risk down (Stay).")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                         base_values=explainer.expected_value, 
                                         data=input_df.iloc[0], 
                                         feature_names=feature_columns),
                        show=False)
    st.pyplot(fig)

# =========================
# SIDEBAR INFO
# =========================
st.sidebar.title("ℹ️ How It Works")
st.sidebar.info("""
### Welcome to Employee Churn Prediction!

This application helps Human Resources departments predict if an employee is likely to quit (churn).

**How does it work?**
It uses an **XGBoost** Machine Learning model that has studied the behavior and demographics of thousands of employees. 

**Smart Recommendations with SHAP:**
Instead of hardcoded rules, this app uses SHAP values to literally look inside the AI's "brain" and identify the top 3 specific reasons *why* this particular employee is at risk. It then translates those mathematical reasons into actionable HR advice.
""")