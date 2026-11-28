
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

from models.cnn_baseline import CustomCNNBaseline
from utils.dataset import get_dataloaders


# =====================================
# 1. CONFIGURATION
# =====================================

EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.01

CHECKPOINT_DIR = "checkpoints/cnn_baseline"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# =====================================
# 2. LOAD DATASET
# =====================================

train_loader, val_loader, _, classes = get_dataloaders(
    batch_size=BATCH_SIZE
)

num_classes = len(classes)

print("Classes:", classes)

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))


# =====================================
# 3. INITIALIZE CNN MODEL
# =====================================

model = CustomCNNBaseline(
    num_classes=num_classes
).to(device)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_params)


# =====================================
# 4. CLASS WEIGHTED LOSS
# =====================================

class_counts = torch.bincount(
    torch.tensor(train_loader.dataset.targets),
    minlength=num_classes
).float()

class_weights = (
    class_counts.sum() /
    (num_classes * class_counts)
).to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# =====================================
# 5. OPTIMIZER
# =====================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


# =====================================
# 6. HISTORY
# =====================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": []
}

best_f1 = -1.0


# =====================================
# 7. TRAINING LOOP
# =====================================

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    train_preds = []
    train_labels = []

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_preds.extend(
            predictions.detach().cpu().tolist()
        )

        train_labels.extend(
            labels.detach().cpu().tolist()
        )

    train_loss = total_loss / len(train_loader.dataset)

    train_acc = accuracy_score(
        train_labels, train_preds
    )


    # =================================
    # VALIDATION
    # =================================

    model.eval()

    val_loss_total = 0.0

    val_preds = []
    val_labels = []

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss_total += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            val_preds.extend(
                predictions.cpu().tolist()
            )

            val_labels.extend(
                labels.cpu().tolist()
            )

    val_loss = (
        val_loss_total / len(val_loader.dataset)
    )

    val_acc = accuracy_score(
        val_labels, val_preds
    )

    val_f1 = f1_score(
        val_labels,
        val_preds,
        average="macro",
        zero_division=0
    )


    # =================================
    # SAVE HISTORY
    # =================================

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)

    history["val_macro_f1"].append(val_f1)


    # =================================
    # PRINT RESULTS
    # =================================

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")

    print(f"Validation Macro F1: {val_f1:.4f}")


    # =================================
    # SAVE BEST CHECKPOINT
    # =================================

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_f1,
                "classes": classes,
                "class_to_idx": train_loader.dataset.class_to_idx
            },
            os.path.join(
                CHECKPOINT_DIR,
                "best_cnn_model.pth"
            )
        )

        print("Best CNN model saved!")

    scheduler.step()


# =====================================
# 8. SAVE CSV
# =====================================

with open("cnn_training_history.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Train Loss",
        "Validation Loss",
        "Train Accuracy",
        "Validation Accuracy",
        "Validation Macro F1"
    ])

    for i in range(EPOCHS):

        writer.writerow([
            i + 1,
            history["train_loss"][i],
            history["val_loss"][i],
            history["train_accuracy"][i],
            history["val_accuracy"][i],
            history["val_macro_f1"][i]
        ])


# =====================================
# 9. PLOT GRAPHS
# =====================================

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(10, 5))

plt.plot(epochs, history["train_loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"], label="Validation Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Custom CNN Training and Validation Loss")

plt.legend()
plt.grid()
plt.savefig("cnn_loss_graph.png", dpi=300)
plt.show()


plt.figure(figsize=(10, 5))

plt.plot(epochs, history["train_accuracy"], label="Train Accuracy")
plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Custom CNN Training and Validation Accuracy")

plt.legend()
plt.grid()
plt.savefig("cnn_accuracy_graph.png", dpi=300)
plt.show()


print("\nCNN training completed!")
print("Best validation Macro F1:", best_f1)
