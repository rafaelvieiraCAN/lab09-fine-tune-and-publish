import matplotlib.pyplot as plt

methods = [
    "Majority",
    "TF-IDF",
    "DistilBERT",
    "Own Messages",
]

scores = [
    0.2917,
    0.8875,
    0.9042,
    0.9500,
]

plt.figure(figsize=(8, 5))
plt.plot(methods, scores, marker="o")
plt.title("Learning Curve Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(True)

plt.savefig(
    "reports/learning_curve.png",
    bbox_inches="tight"
)

print("learning_curve.png created")