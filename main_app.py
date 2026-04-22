import streamlit as st

# We can set global page config here if we want, but since each individual 
# app sets its own page config, it's safer to let them do it (Streamlit 1.36+ allows this).

# Inject Custom CSS for Premium SaaS Look
st.markdown("""
    <style>
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Button Hover Effects */
    .stButton>button {
        transition: all 0.3s ease;
        border-radius: 8px;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border-color: #ff4b4b;
        color: #ff4b4b;
    }
    </style>
""", unsafe_allow_html=True)

pages = {
    "Home": [
        st.Page("home.py", title="AI Decision and Prediction Hub", icon="🏠", default=True)
    ],
    "Machine Learning Models": [
        st.Page("Credit Card Detection/app.py", title="Credit Card Fraud Detection", icon="🔍", url_path="credit_card_fraud"),
        st.Page("EmployeeChurnPrediction/app.py", title="Employee Churn Prediction", icon="💼", url_path="employee_churn"),
        st.Page("dogbreedprediction/app.py", title="Dog Breed Prediction", icon="🐶", url_path="dog_breed"),
        st.Page("AutoSentenceComplete/app.py", title="Sentence AutoCompletion", icon="✍️", url_path="sentence_autocomplete"),
        st.Page("Fake News Detection/app.py", title="Fake News Detection", icon="📰", url_path="fake_news")
    ]
}

pg = st.navigation(pages)
pg.run()
