"""
🐱🐶 Cats vs Dogs Classifier - Streamlit App
Unified frontend + backend in pure Streamlit
Deploy directly to Streamlit Cloud
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import time
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cats vs Dogs Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
MODEL_PATH = "cats_dogs_model.keras"
CONFIDENCE_THRESHOLD = 0.45

# ── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stMetricValue"] { 
        font-size: 1.8rem;
    }
    .stMetric {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Model loading (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained Keras model. Cached so it only loads once."""
    if not Path(MODEL_PATH).exists():
        st.error(f"❌ Model file '{MODEL_PATH}' not found.")
        return None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

def preprocess_image(img: Image.Image) -> np.ndarray:
    """Resize, normalize and expand dims for model input."""
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(model, img: Image.Image) -> dict:
    """Run inference and return structured result."""
    start = time.time()
    processed = preprocess_image(img)
    raw_pred = float(model.predict(processed, verbose=0)[0][0])
    elapsed = round((time.time() - start) * 1000, 1)

    # raw_pred → probability it's a DOG (class 1)
    is_dog = raw_pred > 0.5
    confidence = raw_pred if is_dog else (1.0 - raw_pred)
    label = "dog" if is_dog else "cat"
    uncertain = confidence < CONFIDENCE_THRESHOLD + 0.05

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "raw_score": round(raw_pred, 4),
        "dog_probability": round(raw_pred, 4),
        "cat_probability": round(1.0 - raw_pred, 4),
        "uncertain": uncertain,
        "inference_ms": elapsed,
        "model": "MobileNetV2",
    }

# ── Main app ──────────────────────────────────────────────────────────────────
def main():
    # ── Header ────────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("# 🐾 Cats vs Dogs")
        st.markdown("*AI-Powered Image Classification*")
    
    st.divider()

    # ── Load model ────────────────────────────────────────────────────────────
    with st.spinner("Loading model..."):
        model = load_model()

    if model is None:
        st.stop()

    st.success("✅ Model loaded and ready", icon="✅")

    # ── Main content ──────────────────────────────────────────────────────────
    st.subheader("📸 Upload an Image")
    
    uploaded_file = st.file_uploader(
        "Upload a cat or dog image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Choose a clear image of a cat or dog for best results",
    )

    if uploaded_file is not None:
        # Create two columns for image and results
        col1, col2 = st.columns([1.2, 1], gap="large")
        
        with col1:
            st.markdown("### Uploaded Image")
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True)
        
        with col2:
            st.markdown("### 🔍 Analyzing...")
            
            with st.spinner("Running inference..."):
                result = predict(model, img)
            
            # ── Result Display ────────────────────────────────────────────────
            label = result["label"].upper()
            confidence = result["confidence"]
            uncertain = result["uncertain"]
            emoji = "🐱" if label == "CAT" else "🐶"
            
            # Main result box with color coding
            if confidence >= 0.85:
                color = "green"
                confidence_level = "High"
            elif confidence >= 0.65:
                color = "orange"
                confidence_level = "Medium"
            else:
                color = "red"
                confidence_level = "Low"
            
            # Display result
            st.markdown(f"### {emoji} **{label}**")
            
            # Progress bar for confidence
            st.metric(
                "Confidence Score",
                f"{confidence * 100:.1f}%",
                delta=confidence_level
            )
            
            # Add a progress bar
            st.progress(float(confidence), text=f"Confidence: {confidence * 100:.1f}%")
            
            if uncertain:
                st.warning("⚠️ **Low Confidence** — Try a clearer image", icon="⚠️")
            else:
                st.success("✅ High Confidence Prediction", icon="✅")
        
        # ── Detailed Breakdown ────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📊 Prediction Details")
        
        detail_col1, detail_col2, detail_col3 = st.columns(3)
        
        with detail_col1:
            st.metric(
                "🐱 Cat Probability",
                f"{result['cat_probability'] * 100:.2f}%"
            )
        
        with detail_col2:
            st.metric(
                "🐶 Dog Probability",
                f"{result['dog_probability'] * 100:.2f}%"
            )
        
        with detail_col3:
            st.metric(
                "⚡ Inference Time",
                f"{result['inference_ms']}ms"
            )
        
        # ── Advanced Details ──────────────────────────────────────────────────
        with st.expander("🔬 Advanced Information"):
            col_raw1, col_raw2 = st.columns(2)
            
            with col_raw1:
                st.info(f"**Model**: {result['model']}")
                st.info(f"**Raw Score**: {result['raw_score']:.4f}")
            
            with col_raw2:
                st.info(f"**Input Size**: {IMG_SIZE[0]}×{IMG_SIZE[1]} pixels")
                st.info(f"**Threshold**: {CONFIDENCE_THRESHOLD:.2f}")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.caption("🤖 Powered by TensorFlow & MobileNetV2 | Streamlit Cloud")
        st.caption("🎯 Upload a clear image for best results")

if __name__ == "__main__":
    main()
