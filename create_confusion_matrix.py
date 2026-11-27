import matplotlib.pyplot as plt
import numpy as np

labels = [
    "billing",
    "bike_fault",
    "station",
    "account",
]

cm = np.array([
    [9, 0, 0, 1],
    [0,10, 0, 0],
    [0, 0, 9, 1],
    [0, 0, 0,10],
])

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks(range(4), labels, rotation=45)
plt.yticks(range(4), labels)

for i in range(4):
    for j in range(4):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
        )

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    bbox_inches="tight"
)

print("confusion_matrix.png created")