# evaluate_hybrid_v2.py

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from models.hybrid_vit import HybridCNNViT
from utils.dataset import get_dataloaders


# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 16

CHECKPOINT_PATH = "checkpoints/hybrid_v2/best_hybrid_v2.pth"

OUTPUT_DIR = "evaluation_results/hybrid_v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("HYBRID CNN-ViT V2: MODEL EVALUATION")
print("=" * 60)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

train_loader, val_loader, test_loader, num_classes = get_dataloaders(
    batch_size=BATCH_SIZE
)

print("Number of test images:", len(test_loader.dataset))
print("Number of classes:", num_classes)


# ============================================================
# 3. LOAD BEST MODEL CHECKPOINT
# ============================================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

# Initialize model without downloading pretrained weights.
# The checkpoint will restore the trained model parameters.
model = HybridCNNViT(
    num_classes=num_classes,
    dropout=0.3,
    pretrained=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)
model.eval()

print("\nBest checkpoint loaded successfully!")

if "epoch" in checkpoint:
    print("Best checkpoint epoch:", checkpoint["epoch"])

if "best_val_macro_f1" in checkpoint:
    print(
        "Best validation Macro F1:",
        f'{checkpoint["best_val_macro_f1"]:.4f}'
    )


# ============================================================
# 4. GET CLASS NAMES
# ============================================================

classes = checkpoint.get("classes")

if classes is None:
    classes = getattr(test_loader.dataset, "classes", None)

if classes is None:
    raise ValueError(
        "Class names not found in checkpoint or test dataset."
    )

classes = list(classes)

print("\nClasses:", classes)


# ============================================================
# 5. MODEL EVALUATION
# ============================================================

print("\nEvaluating model on test dataset...")

y_true = []
y_pred = []

total_inference_time = 0.0
total_images = 0

# Warm-up the model before measuring inference time.
# This avoids including initial GPU setup overhead.
with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        _ = model(images)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        break


# Evaluate the complete test dataset.
with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        outputs = model(images)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

        batch_time = end_time - start_time

        total_inference_time += batch_time

        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predictions.cpu().numpy())

        total_images += images.size(0)


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# 6. CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)

average_inference_time = (
    total_inference_time / total_images
) * 1000

throughput = (
    total_images / total_inference_time
    if total_inference_time > 0 else 0
)


# ============================================================
# 7. PRINT OVERALL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("HYBRID CNN-ViT V2: TEST RESULTS")
print("=" * 60)

print(f"Test Images              : {total_images}")
print(f"Test Accuracy            : {accuracy * 100:.2f}%")
print(f"Macro Precision          : {precision * 100:.2f}%")
print(f"Macro Recall             : {recall * 100:.2f}%")
print(f"Macro F1 Score           : {macro_f1 * 100:.2f}%")
print(f"Balanced Accuracy        : {balanced_acc * 100:.2f}%")

print("-" * 60)

print(
    f"Average Inference Time   : "
    f"{average_inference_time:.3f} ms/image"
)

print(f"Inference Throughput     : {throughput:.2f} images/second")

print("=" * 60)


# ============================================================
# 8. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)

report_df.to_csv(
    os.path.join(OUTPUT_DIR, "classification_report.csv")
)


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Hybrid CNN-ViT V2 - Test Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

confusion_matrix_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_v2_confusion_matrix.png"
)

plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Confusion matrix saved:", confusion_matrix_path)


# ============================================================
# 10. SAVE OVERALL METRICS
# ============================================================

metrics = {
    "Model": "Hybrid CNN-ViT V2",
    "Test Images": total_images,
    "Accuracy (%)": accuracy * 100,
    "Macro Precision (%)": precision * 100,
    "Macro Recall (%)": recall * 100,
    "Macro F1 (%)": macro_f1 * 100,
    "Balanced Accuracy (%)": balanced_acc * 100,
    "Inference Time (ms/image)": average_inference_time,
    "Throughput (images/sec)": throughput
}

metrics_df = pd.DataFrame([metrics])

metrics_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_v2_test_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)


# ============================================================
# 11. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "Actual Label": [classes[i] for i in y_true],
    "Predicted Label": [classes[i] for i in y_pred],
    "Correct Prediction": y_true == y_pred
})

predictions_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_v2_test_predictions.csv"
)

predictions_df.to_csv(predictions_path, index=False)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print("Saved files:")
print("1. Classification report:", "classification_report.csv")
print("2. Confusion matrix:", "hybrid_v2_confusion_matrix.png")
print("3. Overall metrics:", "hybrid_v2_test_metrics.csv")
print("4. Predictions:", "hybrid_v2_test_predictions.csv")

print("\nOutput directory:", OUTPUT_DIR)
print("=" * 60)