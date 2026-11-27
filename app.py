import gradio as gr
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

LABELS = [
    "billing",
    "bike_fault",
    "station",
    "account",
]

tokenizer = AutoTokenizer.from_pretrained(
    "models/distilbert"
)

model = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert"
)


def classify(text):
    if not text.strip():
        return {
            label: 0.0
            for label in LABELS
        }

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probabilities = torch.softmax(
        logits,
        dim=1,
    )[0]

    return {
        LABELS[i]: float(probabilities[i])
        for i in range(len(LABELS))
    }


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        lines=4,
        label="Support Ticket"
    ),
    outputs=gr.Label(
        num_top_classes=4
    ),
    title="Lakeshore Ticket Sorter",
    description="DistilBERT Support Ticket Classifier",
)

demo.launch()