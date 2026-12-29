from pathlib import Path
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from preprocessing import preprocess_text

DATA_PATH = Path("C:\\Users\\Hariharan\\Downloads\\Twitter-Hate-Speech-Detection-starter\\Twitter-Hate-Speech-Detection\\hate.csv")
MODEL_DIR = Path("artifacts")
MODEL_DIR.mkdir(exist_ok=True)

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "hate.csv was not found. Place your dataset in the project root."
        )

    df = pd.read_csv(DATA_PATH)
    required = {"tweet", "class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["tweet", "class"]).copy()
    df["processed_tweet"] = df["tweet"].astype(str).apply(preprocess_text)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["processed_tweet"],
        df["class"].astype(int),
        test_size=0.2,
        random_state=42,
        stratify=df["class"].astype(int),
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_df=0.75, min_df=5, max_features=10000
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, zero_division=0))

    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved model artifacts to: {MODEL_DIR.resolve()}")

if __name__ == "__main__":
    main()
