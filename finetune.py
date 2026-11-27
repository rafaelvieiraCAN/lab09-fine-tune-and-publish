"""Fine-tune DistilBERT for ticket classification."""

from pathlib import Path

import evaluate
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"

LABEL_TO_ID = {
    "billing": 0,
    "bike_fault": 1,
    "station": 2,
    "account": 3,
}

ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def load_dataset(csv_file: str) -> Dataset:
    """Load CSV and convert labels to integers."""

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

    accuracy = evaluate.load("accuracy")

    logits, labels = eval_pred

    predictions = logits.argmax(axis=-1)

    return accuracy.compute(
        predictions=predictions,
        references=labels,
    )


def main() -> None:
    """Train DistilBERT."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = load_dataset("data/train.csv")
    valid_dataset = load_dataset("data/valid.csv")

    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
    )

    valid_dataset = valid_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
    )

    train_dataset = train_dataset.remove_columns(
        ["ticket_id", "text"]
    )
    valid_dataset = valid_dataset.remove_columns(
        ["ticket_id", "text"]
    )

    train_dataset.set_format("torch")
    valid_dataset.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=4,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    training_args = TrainingArguments(
        output_dir="models/distilbert",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    results = trainer.evaluate()

    print("\nFINAL RESULTS")
    print(results)

    Path("models").mkdir(exist_ok=True)

    trainer.save_model("models/distilbert")

    tokenizer.save_pretrained("models/distilbert")


if __name__ == "__main__":
    main()