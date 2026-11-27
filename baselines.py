"""Baseline models for Lab 09."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def majority_baseline(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> None:
    """Evaluate majority-class baseline."""

    majority_label = train_df["label"].mode()[0]

    predictions = [majority_label] * len(valid_df)

    accuracy = accuracy_score(valid_df["label"], predictions)

    print("\nMAJORITY BASELINE")
    print(f"Majority label: {majority_label}")
    print(f"Validation accuracy: {accuracy:.4f}")


def tfidf_logistic_regression(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> None:
    """Evaluate TF-IDF + Logistic Regression."""

    vectorizer = TfidfVectorizer()

    x_train = vectorizer.fit_transform(train_df["text"])
    x_valid = vectorizer.transform(valid_df["text"])

    model = LogisticRegression(
        max_iter=1000,
        random_state=2026,
    )

    model.fit(x_train, train_df["label"])

    predictions = model.predict(x_valid)

    accuracy = accuracy_score(valid_df["label"], predictions)

    print("\nTF-IDF + LOGISTIC REGRESSION")
    print(f"Validation accuracy: {accuracy:.4f}")


def main() -> None:
    """Run baseline models."""

    data_dir = Path("data")

    train_df = pd.read_csv(data_dir / "train.csv")
    valid_df = pd.read_csv(data_dir / "valid.csv")

    majority_baseline(train_df, valid_df)

    tfidf_logistic_regression(train_df, valid_df)


if __name__ == "__main__":
    main()