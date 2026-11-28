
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

from models.transformer_baseline import CustomTransformerBaseline
from utils.dataset import get_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

CHECKPOINT_PATH = (
    "checkpoints/transformer_baseline/"
    "best_transformer_model.pth"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

_, _, test_loader, classes = get_dataloaders(
    batch_size=16
)

num_classes = len(classes)

print("Classes:", classes)
print("Test images:", len(test_loader.dataset))


# ==========================================
# 3. LOAD BEST TRANSFORMER CHECKPOINT
# ==========================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

model = CustomTransformerBaseline(
    image_size=224,
    patch_size=16,
    num_classes=num_classes,
    embed_dim=256,
    num_heads=8,
    depth=4,
    mlp_dim=512,
    dropout=0.1
).to(device)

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

print("\nBest checkpoint epoch:", checkpoint["epoch"])

print(
    "Best validation Macro F1:",
    checkpoint["best_val_macro_f1"]
)


# ==========================================
# 4. MODEL PREDICTION
# ==========================================

all_predictions = []
all_labels = []

inference_time = 0.0
total_images = 0

with torch.inference_mode():

    # Warm-up
    dummy_input = torch.randn(
        4, 3, 224, 224
    ).to(device)

    for _ in range(3):
        model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Test dataset evaluation
    for images, labels in test_loader:

        images = images.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        outputs = model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        inference_time += (
            time.perf_counter() - start_time
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

        total_images += images.size(0)


# ==========================================
# 5. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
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


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== TRANSFORMER TEST RESULTS ==========")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")


# ==========================================
# 7. CLASSIFICATION REPORT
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

with open(
    "transformer_classification_report.txt",
    "w"
) as file:

    file.write(report)


# ==========================================
# 8. CONFUSION MATRIX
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

plt.title(
    "Custom Transformer Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "transformer_confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 9. INFERENCE TIME
# ==========================================

average_time = inference_time / total_images

print("\n========== INFERENCE PERFORMANCE ==========")

print("Total test images:", total_images)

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
# 10. SAVE TEST METRICS
# ==========================================

with open(
    "transformer_test_metrics.txt",
    "w"
) as file:

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n")
    file.write(f"Balanced Accuracy: {balanced_acc:.4f}\n")

    file.write(
        f"Inference time/image: {average_time:.6f}\n"
    )

print("\nTransformer evaluation completed!")
