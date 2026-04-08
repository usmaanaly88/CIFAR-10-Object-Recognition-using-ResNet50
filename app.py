import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAR-10 Object Recognition",
    page_icon="🔍",
    layout="centered",
)

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "✈️ Airplane", "🚗 Automobile", "🐦 Bird", "🐱 Cat", "🦌 Deer",
    "🐶 Dog", "🐸 Frog", "🐴 Horse", "🚢 Ship", "🚚 Truck"
]

# ── Load model (cached so it only loads once) ─────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cifar10_resnet_model.keras")

# ── Preprocess image to match training pipeline ───────────────────────────────
def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB")          # ensure 3 channels
    img = img.resize((32, 32))          # CIFAR-10 native size
    arr = np.array(img, dtype=np.float32) / 255.0   # scale [0,1]
    return np.expand_dims(arr, axis=0)  # shape: (1, 32, 32, 3)

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔍 CIFAR-10 Object Recognition")
st.markdown(
    "Upload any image and the **ResNet50** model will predict which of the "
    "10 CIFAR-10 classes it belongs to."
)
st.markdown("---")

# Sidebar: class reference
with st.sidebar:
    st.header("📋 Recognisable Classes")
    for name in CLASS_NAMES:
        st.write(name)
    st.markdown("---")
    st.caption("Model: ResNet50 fine-tuned on CIFAR-10")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image…", type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Prediction")
        with st.spinner("Loading model & predicting…"):
            model = load_model()
            tensor = preprocess(image)
            preds = model.predict(tensor)[0]          # shape: (10,)

        top_idx = int(np.argmax(preds))
        top_conf = float(preds[top_idx]) * 100

        st.success(f"**{CLASS_NAMES[top_idx]}**")
        st.metric("Confidence", f"{top_conf:.1f}%")

        st.markdown("#### All class probabilities")
        # Sort by probability descending
        sorted_indices = np.argsort(preds)[::-1]
        for idx in sorted_indices:
            label = CLASS_NAMES[idx]
            prob  = float(preds[idx])
            st.progress(prob, text=f"{label}  —  {prob*100:.1f}%")

else:
    st.info("👆 Upload an image to get started.")

st.markdown("---")
st.caption("Built with Streamlit · ResNet50 · TensorFlow/Keras")
