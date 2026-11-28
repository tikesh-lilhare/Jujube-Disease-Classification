
import torch
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

from models.hybrid_models import JHCTNet
from utils.dataset import get_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

CHECKPOINT_PATH = "checkpoints/best_hybrid_model.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==========================================
# 2. LOAD DATASET
# ==========================================

_, _, test_loader, classes = get_dataloaders(
    batch_size=16
)

num_classes = len(classes)

print("Classes:", classes)
print("Test images:", len(test_loader.dataset))


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = JHCTNet(
    num_classes=num_classes
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint.get("classes") != classes:
    raise ValueError("Class mapping mismatch!")

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print(
    "Best validation Macro F1:",
    checkpoint["best_val_macro_f1"]
)


# ==========================================
# 4. WARM-UP AND TEST EVALUATION
# ==========================================

all_predictions = []
all_labels = []

inference_time = 0.0
total_images = 0

with torch.inference_mode():

    # Warm-up for more stable timing
    warmup_images = torch.randn(
        4, 3, 224, 224
    ).to(device)

    for _ in range(3):
        model(warmup_images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    for images, labels in test_loader:

        images = images.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        outputs = model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        inference_time += time.perf_counter() - start

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        total_images += images.size(0)


# ==========================================
# 5. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels, all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    all_labels,
    all_predictions
)


print("\n========== FINAL TEST RESULTS ==========")

print(f"Accuracy:          {accuracy * 100:.2f}%")
print(f"Precision:         {precision * 100:.2f}%")
print(f"Recall:            {recall * 100:.2f}%")
print(f"Macro F1:          {macro_f1 * 100:.2f}%")
print(f"Balanced Accuracy: {balanced_acc * 100:.2f}%")


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(num_classes)),
    target_names=classes,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")

print(report)

with open("classification_report.txt", "w") as f:
    f.write(report)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.title("Custom CNN-Transformer Confusion Matrix")

plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)

plt.show()


# ==========================================
# 8. INFERENCE TIME
# ==========================================

average_time = inference_time / total_images

print("\n========== INFERENCE PERFORMANCE ==========")

print("Total images:", total_images)

print(
    "Total inference time:",
    round(inference_time, 4),
    "seconds"
)

print(
    "Average inference time:",
    round(average_time * 1000, 3),
    "ms/image"
)


# ==========================================
# 9. SAVE METRICS
# ==========================================

with open("test_metrics.txt", "w") as f:

    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"Macro F1: {macro_f1:.4f}\n")
    f.write(f"Balanced Accuracy: {balanced_acc:.4f}\n")
    f.write(f"Inference time/image: {average_time:.6f}\n")

print("\nEvaluation completed successfully!")
