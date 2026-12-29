from pathlib import Path
import pickle
import streamlit as st

from preprocessing import preprocess_text

st.set_page_config(
    page_title="Twitter Hate Speech Detection",
    page_icon="💬",
    layout="centered",
)

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "model.pkl"
VECTORIZER_PATH = ARTIFACT_DIR / "tfidf_vectorizer.pkl"

LABELS = {
    0: ("Hate speech", "This text was classified as hate speech."),
    1: ("Offensive language", "This text was classified as offensive language."),
    2: ("Neither", "This text was classified as neither hate speech nor offensive language."),
}

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

st.title("💬 Twitter Hate Speech & Offensive Language Detection")
st.write(
    "Enter a tweet below to classify it as **hate speech**, "
    "**offensive language**, or **neither**."
)

model, vectorizer = load_artifacts()
if model is None:
    st.error(
        "The trained model files are not available. Add `hate.csv` to the project "
        "folder, run `python train_model.py`, and then restart the app."
    )
    st.stop()

tweet = st.text_area("Enter a tweet", height=150, placeholder="Type or paste a tweet here...")

if st.button("Analyze tweet", type="primary", disabled=not tweet.strip()):
    cleaned = preprocess_text(tweet)
    if not cleaned:
        st.warning("Please enter a tweet containing some text.")
    else:
        features = vectorizer.transform([cleaned])
        prediction = int(model.predict(features)[0])
        label, explanation = LABELS.get(prediction, (f"Class {prediction}", ""))
        st.subheader("Prediction")
        st.success(f"**{label}**")
        st.write(explanation)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            st.subheader("Model confidence")
            for class_id, probability in zip(model.classes_, probabilities):
                class_label = LABELS.get(int(class_id), (str(class_id), ""))[0]
                st.write(f"{class_label}: {probability:.1%}")
                st.progress(float(probability))
st.caption(
    "This is an educational text-classification model. "
    "Predictions can be wrong and should not be treated "
    "as definitive judgments about a person or message."
)
