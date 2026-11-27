"""Check whether DistilBERT can be downloaded and loaded."""

from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"


def main() -> None:
    """Load tokenizer and model."""

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=4,
    )

    print("Success!")
    print(type(tokenizer))
    print(type(model))


if __name__ == "__main__":
    main()