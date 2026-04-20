import os
import streamlit as st
from PIL import Image
import torch
from torchvision import models, transforms
import json
import urllib.request

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Dog Breed Predictor", layout="wide")

st.title("🐶 Dog Breed Prediction App")
st.markdown("### Upload a dog image or take a picture to get breed predictions powered by EfficientNet")

def resolve_path(relative_path):
    p1 = os.path.join(os.getcwd(), relative_path)
    if os.path.exists(p1): return p1
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", relative_path)
    if os.path.exists(p2): return p2
    p3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)
    if os.path.exists(p3): return p3
    return p1

try:
    image_path = resolve_path(os.path.join("assets", "dog_breed_image.png"))
    st.image(image_path, width=400)
except Exception:
    pass

# =========================
# LOAD MODEL & LABELS
# =========================
@st.cache_resource(show_spinner="Loading EfficientNet-B0 model...")
def load_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.eval()
    return model

@st.cache_data
def load_labels():
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        with urllib.request.urlopen(url) as response:
            labels = json.loads(response.read().decode())
        return labels
    except Exception:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        return weights.meta["categories"]

model = load_model()
class_labels = load_labels()

# =========================
# PREPROCESSING
# =========================
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# =========================
# PREDICTION FUNCTION
# =========================
def predict_breed(img):
    input_tensor = preprocess(img)
    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():
        output = model(input_batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top10_prob, top10_idx = torch.topk(probabilities, 10)

    results = []
    for prob, idx in zip(top10_prob, top10_idx):
        label = class_labels[idx.item()] if idx.item() < len(class_labels) else f"Class {idx.item()}"
        results.append((label, prob.item()))

    return results

# =========================
# UI LAYOUT
# =========================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📷 Step 1: Provide an Image")
    st.info("💡 **Tips for best results:** Ensure the dog's face is clearly visible!")

    input_method = st.radio("Choose Input Method:", ("Upload Image", "Take a Picture"))
    
    img = None
    if input_method == "Upload Image":
        uploaded_file = st.file_uploader("Choose a dog image...", type=["jpg", "jpeg", "png", "webp"])
        if uploaded_file is not None:
            img = Image.open(uploaded_file).convert("RGB")
            st.image(img, caption="Uploaded Image", use_container_width=True)
    else:
        camera_file = st.camera_input("Take a picture of the dog")
        if camera_file is not None:
            img = Image.open(camera_file).convert("RGB")

with col2:
    if img is not None:
        st.subheader("🔍 Predictions")

        with st.spinner("Analyzing breed..."):
            predictions = predict_breed(img)

        if predictions:
            top_name, top_conf = predictions[0]
            breed_name = top_name.replace("_", " ").title()

            st.success(f"**Top Prediction: {breed_name}** ({top_conf:.1%} AI Certainty)")
            st.markdown("---")
            st.markdown("#### Top 5 Predictions")

            for i, (name, confidence) in enumerate(predictions[:5]):
                display_name = name.replace("_", " ").title()
                col_name, col_bar = st.columns([1, 2])
                with col_name:
                    medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][i]
                    st.markdown(f"{medal} **{display_name}**")
                with col_bar:
                    st.progress(float(confidence))
                    st.caption(f"{confidence:.2%}")

            st.markdown("---")
            st.markdown("#### Detailed Results")
            results_data = [{"Breed": n.replace("_", " ").title(), "Confidence": f"{c:.4%}"} for n, c in predictions]
            st.dataframe(results_data, use_container_width=True)
    else:
        st.subheader("🐾 Waiting for Image...")
        st.info("Provide a dog image on the left to get breed predictions!")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("ℹ️ How It Works")
st.sidebar.info("""
### Welcome to Dog Breed Prediction!

This application uses Deep Learning (Computer Vision) to identify the breed of any dog.

**How does it work?**
The AI model (**EfficientNet**) acts like a digital eye. It has been trained on millions of images and knows how to recognize over 120 different dog breeds by looking at shapes, colors, and textures.

**What is AI Certainty?**
Because the AI can never be 100% human-sure, it provides a "Certainty" score. If it says 90%, it means the math heavily points to that breed!
""")
