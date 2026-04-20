import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")

st.title("🔍 Credit Card Fraud Detection System")
st.markdown("### Detect fraudulent transactions using Machine Learning")

def resolve_path(relative_path):
    # Try relative to current working directory first (usually root 'ml projects')
    p1 = os.path.join(os.getcwd(), relative_path)
    if os.path.exists(p1): return p1
    # Try relative to this file's directory (if __file__ resolves to the subfolder)
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", relative_path)
    if os.path.exists(p2): return p2
    # Try relative to __file__ directly (if __file__ resolves to root main_app.py)
    p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)
    if os.path.exists(p3): return p3
    return p1 # Fallback

try:
    image_path = resolve_path(os.path.join("assets", "credit_card_image.png"))
    st.image(image_path, width=400)
except Exception:
    pass

# =========================
# LOAD PRE-TRAINED ARTIFACTS
# =========================
def load_artifacts():
    model_path = resolve_path(os.path.join("models", "fraud_artifacts.pkl"))
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

artifacts = load_artifacts()

if not artifacts:
    st.error("Model artifacts not found. Please run `training/train_fraud.py` first.")
    st.stop()

model = artifacts['model']
feature_columns = artifacts['feature_columns']
scaling_stats = artifacts['scaling_stats']
evaluation = artifacts['evaluation']

def get_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = get_explainer(model)

# =========================
# TABS
# =========================
tab1, tab2, tab3 = st.tabs(["🔎 Single Transaction", "📁 Batch Upload", "📊 Model Performance"])

# =========================
# TAB 1: SINGLE TRANSACTION
# =========================
with tab1:
    st.subheader("Enter Transaction Features")
    st.markdown("Adjust the real-world metrics below to simulate a transaction:")
    
    col1, col2, col3 = st.columns(3)
    
    st.markdown("💡 **Tip:** Don't know what values to use? Click the button below to auto-fill a known fraudulent pattern.")
    if st.button("⚠️ Auto-Fill Suspicious Pattern"):
        st.session_state["single_V14"] = -8.0
        st.session_state["single_V10"] = -5.0
        st.session_state["single_V12"] = -6.0
        st.session_state["single_V4"] = 5.0
        st.session_state["single_V3"] = -5.0
        st.session_state["single_V17"] = -5.0
        st.session_state["single_V11"] = 4.0
    
    input_dict = {f"V{i}": 0.0 for i in range(1, 29)}
    
    top_features = {
        "Network Security Score": ("V14", "Simulates the risk level of the network the transaction was made on. Higher is generally safer."),
        "Transaction Location Risk": ("V10", "Simulates how far the transaction is from the user's usual locations."),
        "Device Integrity Metric": ("V12", "Evaluates if the device used is recognized and secure."),
        "Historical Fraud Prob": ("V17", "Based on past behavior of this account and similar accounts."),
        "Account Age Factor": ("V11", "Older accounts generally have a different risk profile than brand new ones."),
        "Merchant Risk Score": ("V16", "Evaluates the historical trustworthiness of the merchant."),
        "IP Address Anomaly": ("V4", "Checks if the IP address matches the expected geographic region."),
        "Time of Day Anomaly": ("V3", "Checks if the transaction is happening at an unusual hour for this user."),
        "Amount Deviation": ("V9", "Measures how unusual the purchase amount is compared to typical spending."),
        "Card Type Risk": ("V7", "Different cards (credit, debit, prepaid) have different baseline risks.")
    }
    
    for i, (ui_name, (real_feat, tooltip)) in enumerate(top_features.items()):
        col = [col1, col2, col3][i % 3]
        with col:
            val = st.session_state.get(f"single_{real_feat}", 0.0)
            input_dict[real_feat] = st.slider(ui_name, -10.0, 10.0, float(val), 0.1, key=f"single_{real_feat}", help=tooltip)
    
    amount = st.number_input("💰 Transaction Amount ($)", 0.0, 30000.0, 100.0)
    
    input_dict['Amount_Scaled'] = (amount - scaling_stats['amount_mean']) / scaling_stats['amount_std']
    input_dict['Time_Scaled'] = 0.0  # neutral time
    
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[feature_columns]
    
    if st.button("🚀 Detect Fraud", key="single_btn"):
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]
        
        st.markdown("---")
        
        r1, r2, r3 = st.columns(3)
        
        if pred == 1:
            r1.error("🚨 FRAUDULENT")
        else:
            r1.success("✅ LEGITIMATE")
        
        r2.metric("AI Certainty (Fraud Prob)", f"{prob:.4f}")
        
        if prob > 0.7:
            r3.metric("Risk Level", "🔴 HIGH")
        elif prob > 0.3:
            r3.metric("Risk Level", "🟡 MEDIUM")
        else:
            r3.metric("Risk Level", "🟢 LOW")
            
        st.progress(min(int(prob * 100), 100))
        
        st.markdown("### 🧠 Dynamic AI Explanation")
        st.info("The chart below shows exactly which factors pushed the AI towards or away from flagging this transaction.")
        
        shap_values = explainer.shap_values(input_df)
        
        feat_to_name = {v[0]: k for k, v in top_features.items()}
        
        interactive_features = [v[0] for v in top_features.values()] + ['Amount_Scaled']
        interactive_indices = [feature_columns.index(col) for col in interactive_features]
        non_interactive_indices = [i for i in range(len(feature_columns)) if i not in interactive_indices]
        
        hidden_shap_sum = sum([shap_values[0][i] for i in non_interactive_indices])
        new_base_value = explainer.expected_value + hidden_shap_sum
        
        new_shap_values = np.array([shap_values[0][i] for i in interactive_indices])
        new_data = np.array([input_df.iloc[0, i] for i in interactive_indices])
        new_feature_names = [feat_to_name.get(col, col.replace('_', ' ')) for col in interactive_features]
        
        filtered_explanation = shap.Explanation(
            values=new_shap_values,
            base_values=new_base_value,
            data=new_data,
            feature_names=new_feature_names
        )
        
        fig, ax = plt.subplots(figsize=(8, 4))
        shap.waterfall_plot(filtered_explanation, max_display=12, show=False)
        st.pyplot(fig)

# =========================
# TAB 2: BATCH UPLOAD
# =========================
with tab2:
    st.subheader("Upload CSV for Batch Prediction")
    st.markdown("Upload a CSV file with columns: V1-V28, Amount (Time is optional)")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        
        st.write(f"📋 Loaded **{len(batch_df)}** transactions")
        st.dataframe(batch_df.head(), use_container_width=True)
        
        if st.button("🔍 Run Batch Detection", key="batch_btn"):
            batch_input = batch_df.copy()
            
            if 'Amount' in batch_input.columns:
                batch_input['Amount_Scaled'] = (batch_input['Amount'] - scaling_stats['amount_mean']) / scaling_stats['amount_std']
                batch_input.drop('Amount', axis=1, inplace=True)
            
            if 'Time' in batch_input.columns:
                batch_input['Time_Scaled'] = (batch_input['Time'] - scaling_stats['time_mean']) / scaling_stats['time_std']
                batch_input.drop('Time', axis=1, inplace=True)
            elif 'Time_Scaled' not in batch_input.columns:
                batch_input['Time_Scaled'] = 0.0
            
            if 'Class' in batch_input.columns:
                batch_input.drop('Class', axis=1, inplace=True)
            
            if 'Amount_Scaled' not in batch_input.columns:
                batch_input['Amount_Scaled'] = 0.0
            
            for col in feature_columns:
                if col not in batch_input.columns:
                    batch_input[col] = 0.0
            
            batch_input = batch_input[feature_columns]
            
            preds = model.predict(batch_input)
            probs = model.predict_proba(batch_input)[:, 1]
            
            results = batch_df.copy()
            results['Prediction'] = ['🚨 Fraud' if p == 1 else '✅ Legit' for p in preds]
            results['Fraud_Probability'] = probs
            
            fraud_count = sum(preds)
            legit_count = len(preds) - fraud_count
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Transactions", len(preds))
            c2.metric("Fraudulent", int(fraud_count))
            c3.metric("Legitimate", int(legit_count))
            
            st.dataframe(results, use_container_width=True)
            
            fig = px.histogram(results, x="Fraud_Probability", color="Prediction", 
                               nbins=50, title="Distribution of Fraud Probabilities",
                               color_discrete_map={"🚨 Fraud": "#ff4b4b", "✅ Legit": "#00cc96"})
            st.plotly_chart(fig, use_container_width=True)

# =========================
# TAB 3: MODEL PERFORMANCE
# =========================
with tab3:
    st.subheader("Pre-trained Model Evaluation Metrics")
    
    m1, m2 = st.columns(2)
    
    with m1:
        st.metric("ROC AUC Score", f"{evaluation['auc']:.4f}")
        
        st.markdown("**Classification Report:**")
        report_df = pd.DataFrame(evaluation['report']).transpose()
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
    
    with m2:
        st.markdown("**Confusion Matrix:**")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(evaluation['cm'], annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

# =========================
# SIDEBAR
# =========================
st.sidebar.title("ℹ️ How It Works")
st.sidebar.info("""
### Welcome to Credit Card Fraud Detection!

This application uses a Machine Learning model called **XGBoost** to act like a digital security guard.

**How does it know what is fraud?**
It has studied over 284,000 real-world credit card transactions. By analyzing patterns (like the time of day, the location, and the amount), it learned to spot the tiny, invisible clues that usually mean a transaction is fraudulent.

**Smart Explanations:**
Unlike a simple black box, this AI uses **SHAP** values to explain its decisions. When you simulate a transaction, it will show you a waterfall chart explaining exactly which factors pushed the risk score up or down.
""")
