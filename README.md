# 🐾 Cats vs Dogs Classifier

An AI-powered image classification app that predicts whether an uploaded image contains a cat or a dog using a trained MobileNetV2 neural network.

Built with **pure Streamlit** - simple, elegant, and easy to deploy!

## ✨ Features

- 📸 Upload images (JPG, PNG, WEBP)
- 🤖 AI-powered classification with confidence scores
- 📊 Detailed prediction breakdown (cat/dog probabilities)
- ⚡ Fast inference with MobileNetV2 transfer learning
- 🎨 Beautiful, responsive UI

## 🏗️ Architecture

```
Image Upload → Model Inference → Prediction Result
   (Streamlit UI)  (TensorFlow)    (Confidence %)
```

## 📋 Project Structure

```
crd/
├── app.py                      # Main Streamlit app
├── requirements.txt            # Python dependencies
├── cats_dogs_model.keras       # Trained model
├── .streamlit/
│   └── config.toml            # Streamlit config
├── notebook/
│   └── CatsAndDogs_model.ipynb # Model training
├── README.md
└── DEPLOYMENT_GUIDE.md
```

## 🏃 Quick Start (Local)

### Prerequisites
- Python 3.8+

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Open http://localhost:8501

## ☁️ Deploy to Streamlit Cloud (Recommended)

**Easiest deployment option:**

1. Push your code to GitHub (make sure `cats_dogs_model.keras` is included)

2. Visit https://streamlit.io/cloud

3. Click "New app" and select:
   - Repository: your repo
   - Branch: main
   - Main file path: `app.py`

4. Click "Deploy" 🚀

That's it! Your app is live.

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **ML Model**: TensorFlow/Keras (MobileNetV2)
- **Image Processing**: Pillow, NumPy
- **Hosting**: Streamlit Cloud

## 📚 Model Details

- **Architecture**: MobileNetV2 (transfer learning)
- **Input Size**: 224×224 RGB
- **Classes**: Cat vs Dog (binary)
- **Performance**: 45% confidence threshold

## 📖 See Also

- [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) - Detailed deployment instructions
- [Training Notebook](notebook/CatsAndDogs_model.ipynb) - Model training code

## 🎓 How It Works

1. User uploads an image via the Streamlit UI
2. Image is preprocessed (resized to 224×224, normalized)
3. MobileNetV2 model runs inference
4. Results displayed with confidence score and breakdown

See `DEPLOYMENT_GUIDE.md` for step-by-step instructions.
