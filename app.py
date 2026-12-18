from pathlib import Path
import json
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"

st.set_page_config(page_title="Movie Review Sentiment Analysis", page_icon="🎬", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter an English movie review and the trained Machine Learning model will predict its sentiment.")
model = load_model()

if model is None:
    st.error("Trained model not found. First run `python download_dataset.py` and then `python train.py`.")
    st.stop()

if INFO_PATH.exists():
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    st.caption(f"Selected model: {info.get('model_name', 'Trained ML model')}")

review = st.text_area(
    "Enter your movie review",
    placeholder="Example: The movie was engaging, beautifully acted and thoroughly entertaining.",
    height=160
)

if st.button("Analyze Sentiment", type="primary", width="stretch"):
    if not review.strip():
        st.warning("Please enter a review before analysis.")
    else:
        prediction = int(model.predict([review])[0])
        label = "Positive 😊" if prediction == 1 else "Negative 😞"
        if prediction == 1:
            st.success(f"Predicted Sentiment: {label}")
        else:
            st.error(f"Predicted Sentiment: {label}")

        if hasattr(model, "decision_function"):
            st.caption("This is a text-based prediction, not a measurement of the reviewer's actual feelings.")

st.divider()
st.subheader("How it works")
st.write("Review text → Cleaning → Bag-of-Words / TF-IDF → ML classifier → Positive or Negative")
st.caption("Model performance depends on the training data. Sarcasm and complex context may be difficult to classify.")
