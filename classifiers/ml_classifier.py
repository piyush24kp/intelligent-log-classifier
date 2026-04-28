"""ML classifier: sentence-transformer embeddings + LogisticRegression."""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import EMBEDDING_MODEL, ML_MODEL_PATH, DATA_DIR, CLASSES

_MODEL_PATH = ML_MODEL_PATH
_ENCODER_PATH = ML_MODEL_PATH.replace(".joblib", "_encoder.joblib")


class MLClassifier:
    def __init__(self):
        self._embedder: SentenceTransformer | None = None
        self._lr: LogisticRegression | None = None
        self._encoder: LabelEncoder | None = None

    def _load_embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder

    def train(self, train_csv: str | None = None):
        train_csv = train_csv or os.path.join(DATA_DIR, "processed", "train.csv")
        df = pd.read_csv(train_csv)

        embedder = self._load_embedder()
        print(f"Encoding {len(df)} training samples...")
        X = embedder.encode(df["text"].tolist(), show_progress_bar=True, batch_size=64)

        encoder = LabelEncoder()
        y = encoder.fit_transform(df["label"])

        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        lr.fit(X, y)

        joblib.dump(lr, _MODEL_PATH)
        joblib.dump(encoder, _ENCODER_PATH)
        self._lr = lr
        self._encoder = encoder
        print(f"Model saved to {_MODEL_PATH}")

        # Quick validation report
        val_csv = os.path.join(DATA_DIR, "processed", "test.csv")
        if os.path.exists(val_csv):
            df_val = pd.read_csv(val_csv)
            X_val = embedder.encode(df_val["text"].tolist(), show_progress_bar=False)
            y_val = encoder.transform(df_val["label"])
            y_pred = lr.predict(X_val)
            print("\nValidation report:")
            print(classification_report(y_val, y_pred, target_names=encoder.classes_))

    def _ensure_loaded(self):
        if self._lr is None:
            if not os.path.exists(_MODEL_PATH):
                raise RuntimeError("Model not trained yet. Run MLClassifier().train() first.")
            self._lr = joblib.load(_MODEL_PATH)
            self._encoder = joblib.load(_ENCODER_PATH)
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)

    def classify(self, text: str) -> tuple[str, float]:
        """Return (label, confidence) where confidence is max class probability."""
        self._ensure_loaded()
        embedding = self._embedder.encode([text])
        proba = self._lr.predict_proba(embedding)[0]
        idx = int(np.argmax(proba))
        label = self._encoder.inverse_transform([idx])[0]
        confidence = float(proba[idx])
        return label, confidence

    def classify_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        self._ensure_loaded()
        embeddings = self._embedder.encode(texts, batch_size=64)
        probas = self._lr.predict_proba(embeddings)
        results = []
        for proba in probas:
            idx = int(np.argmax(proba))
            label = self._encoder.inverse_transform([idx])[0]
            confidence = float(proba[idx])
            results.append((label, confidence))
        return results


if __name__ == "__main__":
    clf = MLClassifier()
    clf.train()

    samples = [
        "CPU utilization at 95.3% on server-42",
        "Account locked after multiple invalid password attempts",
        "Deployment pipeline-7 aborted at stage validate due to timeout",
    ]
    print("\nSample predictions:")
    for s in samples:
        label, conf = clf.classify(s)
        print(f"  [{conf:.2%}] {label:20s} | {s}")
