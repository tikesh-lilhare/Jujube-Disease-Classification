
import torch
import time
import os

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

from models.cnn_baseline import CustomCNNBaseline
from utils.dataset import get_dataloaders


# =====================================
# 1. CONFIGURATION
# =====================================

CHECKPOINT_PATH = (
    "checkpoints/cnn_baseline/best_cnn_model.pth"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# =====================================
# 2. LOAD TEST DATASET
# =====================================

_, _, test_loader, classes = get_dataloaders(
    batch_size=16
)

print("Classes:", classes)
print("Test images:", len(test_loader.dataset))


# =====================================
# 3. LOAD TRAINED CNN MODEL
# =====================================

model = CustomCNNBaseline(
    num_classes=len(classes)
).to(device)

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint["classes"] != classes:
    raise ValueError("Class mapping mismatch!")

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print(
    "Best validation Macro F1:",
    checkpoint["best_val_macro_f1"]
)


# =====================================
# 4. MODEL PREDICTION
# =====================================

all_predictions = []
all_labels = []

inference_time = 0.0
total_images = 0

with torch.inference_mode():

    # Warm-up
    dummy = torch.randn(
        4, 3, 224, 224
    ).to(device)

    for _ in range(3):
        model(dummy)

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

        inference_time += (
            time.perf_counter() - start
        )

        predictions = torch.argmax(
            outputs, dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

        total_images += images.size(0)


# =====================================
# 5. CALCULATE METRICS
# =====================================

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


# =====================================
# 6. DISPLAY RESULTS
# =====================================

print("\n========== CNN TEST RESULTS ==========")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")


# =====================================
# 7. CLASSIFICATION REPORT
# =====================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open("cnn_classification_report.txt", "w") as file:
    file.write(report)


# =====================================
# 8. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(classes)))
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

plt.title("Custom CNN Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "cnn_confusion_matrix.png",
    dpi=300
)

plt.show()


# =====================================
# 9. INFERENCE TIME
# =====================================

average_time = inference_time / total_images

print("\n========== CNN PERFORMANCE ==========")

print("Total test images:", total_images)

print(
    "Average inference time:",
    round(average_time * 1000, 3),
    "ms/image"
)


# =====================================
# 10. SAVE TEST METRICS
# =====================================

with open("cnn_test_metrics.txt", "w") as file:

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n")
    file.write(f"Balanced Accuracy: {balanced_acc:.4f}\n")
    file.write(
        f"Inference time/image: {average_time:.6f}\n"
    )

print("\nCNN evaluation completed!")
