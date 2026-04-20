import os
import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Fake News Detector", layout="wide")

st.title("📰 Fake News Detection System")
st.markdown("### Distinguish between REAL and FAKE news using Machine Learning")

def resolve_path(relative_path):
    p1 = os.path.join(os.getcwd(), relative_path)
    if os.path.exists(p1): return p1
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", relative_path)
    if os.path.exists(p2): return p2
    p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)
    if os.path.exists(p3): return p3
    return p1

try:
    image_path = resolve_path(os.path.join("assets", "fake_news_image.png"))
    st.image(image_path, width=400)
except Exception:
    pass

# =========================
# LOAD PRE-TRAINED ARTIFACTS
# =========================
@st.cache_resource(show_spinner="Loading pre-trained NLP model...")
def load_artifacts():
    model_path = resolve_path(os.path.join("models", "fakenews_artifacts.pkl"))
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

artifacts = load_artifacts()

if not artifacts:
    st.error("Model artifacts not found. Please run `training/train_fakenews.py` first.")
    st.stop()

model = artifacts['model']
vectorizer = artifacts['vectorizer']
acc = artifacts['accuracy']

# =========================
# UI LAYOUT
# =========================
st.markdown(f"**Model Accuracy on Test Set:** `{acc:.2%}` 🎯")
st.markdown("---")

st.subheader("🕵️‍♂️ Analyze a News Article")
st.info("💡 **How to use:** Paste a few paragraphs from a news article below. The AI looks for sensational language, emotional manipulation, and linguistic patterns commonly found in fake news. (It works best on political or hard news rather than opinion pieces).")
user_input = st.text_area("Paste the text of a news article here:", height=250, 
                          placeholder="E.g., The city council today announced a new initiative to plant 10,000 trees...")

if st.button("🔍 Analyze News", use_container_width=True):
    if len(user_input.strip()) < 50:
        st.warning("⚠️ Please provide a longer text for accurate analysis (at least 50 characters).")
    else:
        with st.spinner("Analyzing text patterns..."):
            vec_input = vectorizer.transform([user_input])
            
            prediction = model.predict(vec_input)[0]
            
            probs = model.predict_proba(vec_input)[0]
            confidence = probs.max()
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if confidence < 0.60:
                    st.warning("⚠️ UNCLEAR - The model is not confident enough. Please provide more context.")
                elif prediction == "FAKE":
                    st.error("🚨 THIS ARTICLE APPEARS TO BE FAKE NEWS")
                else:
                    st.success("✅ THIS ARTICLE APPEARS TO BE REAL NEWS")
                    
            with col2:
                st.metric("Confidence Score", f"{confidence:.1%}")
                
            st.progress(float(confidence))
            
            st.markdown("---")
            st.info("💡 *It is a helpful analytical tool, but it should never replace official fact-checkers or your own critical thinking!*")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("ℹ️ How It Works")
st.sidebar.info("""
### Welcome to Fake News Detection!

This application uses Natural Language Processing (NLP) to read text just like a human would.

**How does it work?**
It analyzes the *style* of the writing. Fake news is often written in a very specific, sensationalized, or highly emotional way to grab clicks. Real news is usually written in a more neutral, journalistic tone. The AI has read thousands of articles and learned the difference!

*Note: This is an analytical tool and should not replace critical thinking or official fact-checkers.*
""")
