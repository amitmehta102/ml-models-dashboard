import streamlit as st
import os

st.set_page_config(page_title="AI Models Hub", layout="wide")

DIR = os.path.dirname(os.path.abspath(__file__))

# Hero Section
try:
    st.image(os.path.join(DIR, "assets", "hero_image.png"), width=700)
except Exception:
    pass

st.title("🤖 AI Decision and Prediction Hub")
st.markdown("### Welcome to the centralized hub for all your Machine Learning projects!")
st.markdown("Select a model below to begin.")

st.markdown("---")

# Grid layout for models
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Fraud & NLP")
    try: st.image(os.path.join(DIR, "assets", "credit_card_image.png"), width=250)
    except: pass
    if st.button("🔍 Credit Card Fraud", use_container_width=True):
        st.switch_page("Credit Card Detection/app.py")
        
    st.markdown("<br>", unsafe_allow_html=True)
    try: st.image(os.path.join(DIR, "assets", "autocomplete_image.png"), width=250)
    except: pass
    if st.button("✍️ Sentence AutoComplete", use_container_width=True):
        st.switch_page("AutoSentenceComplete/app.py")

with col2:
    st.subheader("Corporate & Media")
    try: st.image(os.path.join(DIR, "assets", "churn_image.png"), width=250)
    except: pass
    if st.button("💼 Customer Churn", use_container_width=True):
        st.switch_page("customerchurnprediction/app.py")
        
    st.markdown("<br>", unsafe_allow_html=True)
    try: st.image(os.path.join(DIR, "assets", "fake_news_image.png"), width=250)
    except: pass
    if st.button("📰 Fake News Detection", use_container_width=True):
        st.switch_page("Fake News Detection/app.py")

with col3:
    st.subheader("Computer Vision")
    try: st.image(os.path.join(DIR, "assets", "dog_breed_image.png"), width=250)
    except: pass
    if st.button("🐶 Dog Breed Prediction", use_container_width=True):
        st.switch_page("dogbreedprediction/app.py")
