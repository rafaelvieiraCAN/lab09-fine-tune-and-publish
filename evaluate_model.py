"""Evaluate the trained DistilBERT model on the test set."""

import evaluate
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from transformers import Trainer

LABEL_TO_ID = {
    "billing": 0,
    "bike_fault": 1,
    "station": 2,
    "account": 3,
}


def load_dataset(csv_file: str) -> Dataset:
    """Load test dataset."""

    df = pd.read_csv(csv_file)

    df["label"] = df["label"].map(LABEL_TO_ID)

    return Dataset.from_pandas(df)


def tokenize_function(examples, tokenizer):
    """Tokenize text."""

    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )


def compute_metrics(eval_pred):
    """Compute accuracy."""

    metric = evaluate.load("accuracy")

    logits, labels = eval_pred

    predictions = logits.argmax(axis=-1)

    return metric.compute(
        predictions=predictions,
        references=labels,
    )


def main() -> None:
    """Evaluate saved model."""

    tokenizer = AutoTokenizer.from_pretrained(
        "models/distilbert"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "models/distilbert"
    )

    test_dataset = load_dataset(
        "data/test.csv"
    )

    test_dataset = test_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
    )

    test_dataset = test_dataset.remove_columns(
        ["ticket_id", "text"]
    )

    test_dataset.set_format("torch")

    trainer = Trainer(
        model=model,
        compute_metrics=compute_metrics,
    )

    results = trainer.evaluate(
        test_dataset
    )

    print("\nFINAL TEST RESULTS")
    print(results)


if __name__ == "__main__":
    main()