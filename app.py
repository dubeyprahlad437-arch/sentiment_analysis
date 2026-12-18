
from pathlib import Path
import zipfile
import urllib.request

import joblib
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"

DATASET_URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
)

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


@st.cache_resource
def load_or_train_model():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    archive = DATA_DIR / "aclImdb_v1.tar.gz"

    if not archive.exists():
        urllib.request.urlretrieve(DATASET_URL, archive)

    import tarfile

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(DATA_DIR, filter="data")

    dataset = DATA_DIR / "aclImdb"

    texts = []
    labels = []

    for folder_name, label in [("neg", 0), ("pos", 1)]:

        folder = dataset / "train" / folder_name

        for file in folder.glob("*.txt"):

            texts.append(
                clean_text(
                    file.read_text(
                        encoding="utf-8",
                        errors="ignore"
                    )
                )
            )

            labels.append(label)

    if len(texts) == 0:
        raise RuntimeError("IMDb training dataset is empty.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            solver="liblinear"
        ))
    ])

    model.fit(texts, labels)

    joblib.dump(model, MODEL_PATH)

    return model


st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Analyze English movie reviews using Machine Learning."
)

st.info(
    "First startup downloads the IMDb dataset and trains the model. "
    "This can take several minutes."
)

try:
    with st.spinner("Loading or training Machine Learning model..."):
        model = load_or_train_model()

    st.success("Machine Learning model is ready!")

    review = st.text_area(
        "Enter your movie review",
        placeholder="The movie was amazing and entertaining!",
        height=160
    )

    if st.button(
        "Analyze Sentiment",
        type="primary",
        width="stretch"
    ):

        if not review.strip():
            st.warning("Please enter a movie review.")

        else:
            prediction = int(model.predict([review])[0])

            if prediction == 1:
                st.success("Positive Sentiment 😊")
            else:
                st.error("Negative Sentiment 😞")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([review])[0]
                confidence = max(probabilities) * 100

                st.metric(
                    "Model confidence",
                    f"{confidence:.2f}%"
                )

except Exception as error:
    st.error("The model could not be loaded or trained.")
    st.exception(error)

st.divider()

st.subheader("How it works")

st.write(
    "Movie Review → Text Cleaning → TF-IDF "
    "→ Logistic Regression → Sentiment Prediction"
)

