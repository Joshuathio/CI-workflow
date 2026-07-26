"""
modelling.py
Script training untuk MLflow Project (Workflow-CI).

Menerima path dataset preprocessing sebagai argumen, melatih model final
(TF-IDF + Random Forest, class_weight=balanced — hasil terbaik dari
eksperimen di repo Eksperimen_SML_Ahmad-Raihan), dan mencatatnya via
MLflow autolog + manual logging.
"""

import argparse
import re
import string
import json

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="namadataset_preprocessing/hoax_preprocessing.csv")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_features", type=int, default=3000)
    args = parser.parse_args()

    df = pd.read_csv(args.data_path)
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    mlflow.sklearn.autolog(disable=True)  # kita log manual supaya lebih rapi

    with mlflow.start_run():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=args.max_features, ngram_range=(1, 2), min_df=2)),
            ("clf", RandomForestClassifier(
                n_estimators=args.n_estimators, random_state=42, class_weight="balanced"
            )),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }

        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_features", args.max_features)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, "model")

        cm = confusion_matrix(y_test, y_pred).tolist()
        with open("confusion_matrix.json", "w") as f:
            json.dump({"confusion_matrix": cm, **metrics}, f, indent=2)
        mlflow.log_artifact("confusion_matrix.json")

        # Simpan juga sebagai joblib mandiri, dipakai serve.py di Docker image
        # (tidak bergantung pada akses ke MLflow tracking server saat serving)
        joblib.dump(pipeline, "model_pipeline.joblib")

        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
