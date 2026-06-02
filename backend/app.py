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
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
MODEL_PATH = "cats_dogs_model.keras"
CONFIDENCE_THRESHOLD = 0.45

# ── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {
        max-width: 600px;
        margin: 0 auto;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border: 2px solid #e0e0e0;
    }
    .cat-result {
        border-color: #ff9500;
        background-color: #fff8f0;
    }
    .dog-result {
        border-color: #1f77b4;
        background-color: #f0f8ff;
    }
    .label {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .confidence {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 0.25rem;
    }
    .uncertain {
        color: #ff6b6b;
        font-weight: bold;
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
    st.markdown('<p style="font-size: 2.5rem; font-weight: bold; text-align: center; margin-bottom: 0.5rem;">🐾 Cats vs Dogs</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #888; margin-top: 0; font-size: 1rem; margin-bottom: 2rem;">AI-powered Image Classification</p>', unsafe_allow_html=True)
    
    st.divider()

    # ── Load model ────────────────────────────────────────────────────────────
    with st.spinner("Loading model..."):
        model = load_model()

    if model is None:
        st.stop()

    st.success("✅ Model loaded and ready")
    st.divider()

    # ── Upload section ────────────────────────────────────────────────────────
    st.subheader("📸 Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose a cat or dog image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # Display uploaded image
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        
        st.divider()
        
        # ── Prediction ────────────────────────────────────────────────────────
        st.subheader("🔍 Prediction")
        
        with st.spinner("Analyzing image..."):
            result = predict(model, img)
        
        # ── Result Display ────────────────────────────────────────────────────
        label = result["label"].upper()
        confidence = result["confidence"]
        uncertain = result["uncertain"]
        emoji = "🐱" if label == "CAT" else "🐶"
        
        # Color-coded result box
        result_color = "cat-result" if label == "CAT" else "dog-result"
        
        result_html = f"""
        <div class="result-box {result_color}">
            <div class="label">{emoji} {label}</div>
            <div class="confidence">
                Confidence: <strong>{confidence * 100:.1f}%</strong>
            </div>
        """
        
        if uncertain:
            result_html += '<div class="confidence uncertain">⚠️ Low confidence - prediction uncertain</div>'
        
        result_html += f"""
            <div class="confidence" style="font-size: 0.9rem; margin-top: 0.75rem; color: #999;">
                🐱 Cat: {result['cat_probability'] * 100:.1f}% | 🐶 Dog: {result['dog_probability'] * 100:.1f}%
            </div>
            <div class="confidence" style="font-size: 0.8rem; color: #ccc; margin-top: 0.5rem;">
                Inference time: {result['inference_ms']}ms
            </div>
        </div>
        """
        
        st.markdown(result_html, unsafe_allow_html=True)
        
        # ── Details expander ────────────────────────────────────────────────────
        with st.expander("📊 View Details"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Cat Probability", f"{result['cat_probability'] * 100:.2f}%")
            with col2:
                st.metric("Dog Probability", f"{result['dog_probability'] * 100:.2f}%")
            with col3:
                st.metric("Inference Time", f"{result['inference_ms']}ms")

    st.divider()
    
    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align: center; color: #999; font-size: 0.9rem; margin-top: 2rem;">
        <p>🤖 Powered by TensorFlow & MobileNetV2</p>
        <p style="font-size: 0.8rem;">Upload a clear image of a cat or dog for best results</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

                emoji = "🐶" if result["label"] == "dog" else "🐱"
                conf_pct = result["confidence"] * 100

                color = "#2ecc71" if conf_pct >= 85 else "#f39c12" if conf_pct >= 65 else "#e74c3c"

                st.markdown(
                    f"""
                    <div class="result-box" style="border:2px solid {color}; background:{color}18;">
                        <h2 style="margin:0; font-size:2rem;">{emoji} {result['label'].upper()}</h2>
                        <p style="font-size:1.4rem; margin:0.3rem 0; color:{color};">
                            <strong>{conf_pct:.1f}%</strong> confidence
                        </p>
                        <p style="color:#888; font-size:0.85rem; margin:0;">
                            Inference: {result['inference_ms']} ms
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.metric("🐱 Cat probability", f"{result['cat_probability']*100:.1f}%")
                st.metric("🐶 Dog probability", f"{result['dog_probability']*100:.1f}%")

                if result["uncertain"]:
                    st.warning("⚠️ Low confidence — try a clearer image.")

                with st.expander("Raw JSON response"):
                    st.json(result)

    # ── API Docs Tab ──────────────────────────────────────────────────────────
    with tab_api:
        st.subheader("REST-Style API via Next.js Proxy")
        st.info(
            "Your Next.js frontend on Vercel exposes `/api/predict` which forwards "
            "requests to this Streamlit app. Use that endpoint in production."
        )

        st.markdown("#### POST `/api/predict`")
        st.markdown(
            """
            | Field | Type | Description |
            |-------|------|-------------|
            | `image` | `string` | Base64-encoded image (data URL or raw) |
            """
        )

        st.markdown("**Example request (JavaScript):**")
        st.code(
            """
const formData = new FormData();
formData.append('image', file);

const res = await fetch('/api/predict', {
  method: 'POST',
  body: formData,
});
const data = await res.json();
// { label: "dog", confidence: 0.97, dog_probability: 0.97, ... }
            """,
            language="javascript",
        )

        st.markdown("**Example response:**")
        st.code(
            json.dumps(
                {
                    "label": "dog",
                    "confidence": 0.9732,
                    "raw_score": 0.9732,
                    "dog_probability": 0.9732,
                    "cat_probability": 0.0268,
                    "uncertain": False,
                    "inference_ms": 42.1,
                    "model": "MobileNetV2",
                },
                indent=2,
            ),
            language="json",
        )

        st.markdown("#### GET `/api/health`")
        st.code(
            json.dumps({"status": "ok", "model_loaded": True}, indent=2), language="json"
        )

    # ── Batch Tab ─────────────────────────────────────────────────────────────
    with tab_batch:
        st.subheader("Batch Prediction")
        files = st.file_uploader(
            "Upload multiple images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )

        if files:
            results = []
            progress = st.progress(0, text="Processing...")
            for i, f in enumerate(files):
                img = Image.open(f)
                r = predict(model, img)
                r["filename"] = f.name
                results.append(r)
                progress.progress((i + 1) / len(files), text=f"Processing {f.name}...")

            progress.empty()
            st.success(f"✅ Processed {len(results)} images")

            # Display table
            import pandas as pd
            df = pd.DataFrame(
                [
                    {
                        "File": r["filename"],
                        "Prediction": r["label"].upper(),
                        "Confidence": f"{r['confidence']*100:.1f}%",
                        "Cat %": f"{r['cat_probability']*100:.1f}%",
                        "Dog %": f"{r['dog_probability']*100:.1f}%",
                        "Time (ms)": r["inference_ms"],
                    }
                    for r in results
                ]
            )
            st.dataframe(df, use_container_width=True)

            # Download results as JSON
            json_bytes = json.dumps(results, indent=2).encode()
            st.download_button(
                "⬇️ Download results (JSON)",
                data=json_bytes,
                file_name="predictions.json",
                mime="application/json",
            )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "🐾 Cats vs Dogs Classifier · MobileNetV2 · TensorFlow · Streamlit Cloud"
    )


if __name__ == "__main__":
    main()
