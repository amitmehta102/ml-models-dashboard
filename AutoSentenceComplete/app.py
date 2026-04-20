import os
import streamlit as st
import random
import re
from transformers import pipeline

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Sentence AutoComplete", layout="wide")

# =========================
# LOAD TRANSFORMER MODEL
# =========================
@st.cache_resource(show_spinner="Loading Advanced HuggingFace Transformer Model (DistilGPT-2)...")
def load_model():
    try:
        generator = pipeline('text-generation', model='distilgpt2')
        return generator
    except Exception as e:
        st.error(f"Failed to load transformer model: {e}")
        return None

generator = load_model()

def get_next_word_predictions(seed, generator, temperature=0.7):
    if not generator:
        return []
        
    try:
        outputs = generator(
            seed, 
            max_new_tokens=5,
            num_return_sequences=3, 
            temperature=temperature,
            do_sample=True,
            pad_token_id=50256 # EOS token
        )
        
        predictions = []
        for out in outputs:
            generated_text = out['generated_text']
            new_text = generated_text[len(seed):].strip()
            if new_text:
                split_text = re.split(r'[.!?\n]', new_text)[0]
                words = split_text.split()
                short_text = " ".join(words[:min(len(words), 4)])
                
                if short_text and short_text not in predictions:
                    predictions.append(short_text)
                    
        return predictions
    except Exception as e:
        st.error(f"Error during generation: {e}")
        return []

# =========================
# UI LAYOUT
# =========================
st.title("✍️ AI Sentence AutoComplete")
st.markdown("### Powered by DistilGPT-2 Transformer")

def resolve_path(relative_path):
    p1 = os.path.join(os.getcwd(), relative_path)
    if os.path.exists(p1): return p1
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", relative_path)
    if os.path.exists(p2): return p2
    p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)
    if os.path.exists(p3): return p3
    return p1

try:
    image_path = resolve_path(os.path.join("assets", "autocomplete_image.png"))
    st.image(image_path, width=400)
except Exception:
    pass

st.markdown("---")

st.info("💡 **How to use:** Start typing a sentence below. The AI will look at your context and predict how to finish your thought using a deep learning transformer model!")

col_input, col_settings = st.columns([3, 1])

with col_input:
    user_input = st.text_input("Type the beginning of your sentence:", placeholder="E.g., The secret to a happy life is...")

with col_settings:
    creativity = st.slider("Creativity (Temperature)", min_value=0.1, max_value=1.5, value=0.7, step=0.1, 
                           help="Lower values make the AI more predictable. Higher values make it more creative and random.")

if st.button("🔮 AutoComplete", use_container_width=True):
    if not user_input.strip():
        st.warning("⚠️ Please type something first!")
    else:
        with st.spinner("AI is thinking..."):
            st.subheader("✨ AI Suggestions")
            
            options = get_next_word_predictions(user_input, generator, temperature=creativity)
                
            if not options:
                st.info("The AI couldn't generate a good completion. Try rephrasing!")
            else:
                for i, opt in enumerate(options):
                    st.success(f"**Option {i+1}:** {user_input} **{opt}**")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("ℹ️ How It Works")
st.sidebar.info("""
### Welcome to AI AutoComplete!

This application has been upgraded from a basic N-Gram model to a **Deep Learning Transformer (DistilGPT-2)** from HuggingFace!

**How does it work?**
Unlike old models that just guessed the next word based on statistics, this Transformer actually understands *context* and *grammar*. It was trained on massive amounts of internet text and can generate highly realistic, creative, and coherent sentences.

**Adjustable Creativity:**
Use the Creativity slider to control the AI. A lower score makes it give the most obvious, safe answer. A higher score makes it take risks and say unexpected things!
""")