import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from sklearn.metrics import accuracy_score, classification_report

LABELS = [
    "billing",
    "bike_fault",
    "station",
    "account",
]

LABEL_TO_ID = {
    "billing": 0,
    "bike_fault": 1,
    "station": 2,
    "account": 3,
}


def main():
    df = pd.read_csv("data/own_messages.csv")

    tokenizer = AutoTokenizer.from_pretrained(
        "models/distilbert"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "models/distilbert"
    )

    texts = df["text"].tolist()

    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    predictions = logits.argmax(dim=1).tolist()

    actual = [
        LABEL_TO_ID[label]
        for label in df["label"]
    ]

    accuracy = accuracy_score(
        actual,
        predictions,
    )

    print("\n=== OWN MESSAGES RESULTS ===")
    print(f"Accuracy: {accuracy:.4f}\n")

    print(
        classification_report(
            actual,
            predictions,
            target_names=LABELS,
        )
    )


if __name__ == "__main__":
    main()