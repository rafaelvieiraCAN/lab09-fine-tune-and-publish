# Lakeshore Ticket Sorter: Fine-Tuning Against a Baseline

## What it does

This project classifies bike-share support tickets into four categories:

- billing
- bike_fault
- station
- account

## How to run

```bash
python prepare.py
python baselines.py
python finetune.py
python evaluate_model.py
```

## Results

Test Accuracy: 90.42%

Own Messages Accuracy: 95.00%

## Limitations

The dataset was synthetically generated and may not fully represent real customer support messages.
```
Space: none, fallback used

Reason:
Local Gradio application was used to demonstrate the published model functionality.
## Deployment

Space: none, fallback used.

A local Gradio application was used to demonstrate the model because a Hugging Face Space was not deployed. The model is publicly available through the Hugging Face model repository.