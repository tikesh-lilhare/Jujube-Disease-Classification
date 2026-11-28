import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

from models.hybrid_vit import HybridCNNViT
from utils.dataset import get_dataloaders

# 1. CONFIGURATION
STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 20
BATCH_SIZE = 16
CHECKPOINT_DIR = "checkpoints/hybrid_v2"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)

# 2. LOAD DATASET
train_loader, val_loader, _, classes = get_dataloaders(
    batch_size=BATCH_SIZE
)
num_classes = len(classes)
print("\nClasses:", classes)
print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))

# 3. INITIALIZE MODEL
model = HybridCNNViT(
    num_classes=num_classes,
    dropout=0.3,
    pretrained=True
).to(device)

print("\nTotal parameters:",
      sum(p.numel() for p in model.parameters()))

print(
    "Initial trainable parameters:",
    sum(p.numel() for p in model.parameters()
        if p.requires_grad)
)

# 4. CLASS WEIGHTED LOSS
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
print("\nClass counts:", class_counts.tolist())
print("Class weights:", class_weights.cpu().tolist())

# 5. TRAINING HISTORY
history = {
    "epoch": [],
    "stage": [],
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "train_macro_f1": [],
    "val_macro_f1": [],
    "learning_rate": []
}
best_f1 = -1.0
best_epoch = 0

# 6. TRAINING FUNCTION
def train_one_epoch(model, loader, optimizer):

    model.train()

    running_loss = 0.0

    all_preds = []
    all_labels = []

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        all_preds.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )
    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(
        all_labels, all_preds
    )
    epoch_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1

# 7. VALIDATION FUNCTION
def validate(model, loader):

    model.eval()

    running_loss = 0.0

    all_preds = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_preds.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels, all_preds
    )

    epoch_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1

# 8. OPTIMIZER CREATION
def create_optimizer(stage):

    if stage == 1:

        parameter_groups = [
            {
                "params": model.cnn.parameters(),
                "lr": 1e-4
            },
            {
                "params": model.fusion.parameters(),
                "lr": 1e-4
            },
            {
                "params": model.feature_projection.parameters(),
                "lr": 3e-4
            },
            {
                "params": model.classifier.parameters(),
                "lr": 3e-4
            }
        ]

    else:

        parameter_groups = [
            {
                "params": model.cnn.parameters(),
                "lr": 5e-5
            },
            {
                "params": model.fusion.parameters(),
                "lr": 5e-5
            },
            {
                "params": model.feature_projection.parameters(),
                "lr": 1e-4
            },
            {
                "params": model.vit_encoder.layers[-2:].parameters(),
                "lr": 1e-5
            },
            {
                "params": model.vit_encoder.ln.parameters(),
                "lr": 1e-5
            },
            {
                "params": model.classifier.parameters(),
                "lr": 1e-4
            }
        ]

    return optim.AdamW(
        parameter_groups,
        weight_decay=0.01
    )

# 9. BEST MODEL CHECKPOINT
def save_best_checkpoint(epoch, stage, val_f1):

    global best_f1, best_epoch

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_epoch = epoch

        torch.save(
            {
                "epoch": epoch,
                "stage": stage,
                "model_state_dict": model.state_dict(),
                "best_val_macro_f1": best_f1,
                "classes": classes,
                "class_to_idx": train_loader.dataset.class_to_idx
            },
            os.path.join(
                CHECKPOINT_DIR,
                "best_hybrid_v2.pth"
            )
        )

        print("Best Hybrid V2 checkpoint saved!")

# 10. GENERAL TRAINING LOOP
def run_training_stage(
    stage,
    epochs,
    start_epoch
):

    optimizer = create_optimizer(stage)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    for local_epoch in range(epochs):

        epoch = start_epoch + local_epoch

        print("\n" + "=" * 55)

        print(
            f"STAGE {stage} | EPOCH "
            f"{local_epoch + 1}/{epochs}"
        )

        print("=" * 55)

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss, val_acc, val_f1 = validate(
            model,
            val_loader
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_acc:.4f}")
        print(f"Training Macro F1: {train_f1:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Validation Macro F1: {val_f1:.4f}")

        print(f"Learning Rate: {current_lr:.7f}")

        history["epoch"].append(epoch)
        history["stage"].append(stage)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        history["train_macro_f1"].append(train_f1)
        history["val_macro_f1"].append(val_f1)

        history["learning_rate"].append(current_lr)

        save_best_checkpoint(
            epoch,
            stage,
            val_f1
        )

        scheduler.step()

# 11. STAGE 1: FROZEN ViT
print("\nSTARTING STAGE 1")

model.set_vit_trainable(
    last_n_blocks=0
)
run_training_stage(
    stage=1,
    epochs=STAGE1_EPOCHS,
    start_epoch=1
)

# 12. STAGE 2: FINE-TUNE LAST 2 BLOCKS
print("\nSTARTING STAGE 2")
model.set_vit_trainable(
    last_n_blocks=2
)
print(
    "Trainable parameters after unfreezing:",
    sum(p.numel() for p in model.parameters()
        if p.requires_grad)
)
run_training_stage(
    stage=2,
    epochs=STAGE2_EPOCHS,
    start_epoch=STAGE1_EPOCHS + 1
)

# 13. SAVE TRAINING HISTORY
with open(
    "hybrid_v2_training_history.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Stage",
        "Train Loss",
        "Validation Loss",
        "Train Accuracy",
        "Validation Accuracy",
        "Train Macro F1",
        "Validation Macro F1",
        "Learning Rate"
    ])

    for i in range(len(history["epoch"])):

        writer.writerow([
            history["epoch"][i],
            history["stage"][i],
            history["train_loss"][i],
            history["val_loss"][i],
            history["train_accuracy"][i],
            history["val_accuracy"][i],
            history["train_macro_f1"][i],
            history["val_macro_f1"][i],
            history["learning_rate"][i]
        ])

# 14. PLOT LOSS
epochs_range = history["epoch"]
plt.figure(figsize=(10, 5))
plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)
plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)
plt.axvline(
    x=STAGE1_EPOCHS,
    linestyle="--",
    label="Stage 2 starts"
)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Hybrid CNN-ViT V2 Loss")
plt.legend()
plt.grid()
plt.savefig(
    "hybrid_v2_loss.png",
    dpi=300
)
plt.show()

# 15. PLOT ACCURACY
plt.figure(figsize=(10, 5))
plt.plot(
    epochs_range,
    history["train_accuracy"],
    label="Training Accuracy"
)
plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)
plt.axvline(
    x=STAGE1_EPOCHS,
    linestyle="--",
    label="Stage 2 starts"
)
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Hybrid CNN-ViT V2 Accuracy")
plt.legend()
plt.grid()
plt.savefig(
    "hybrid_v2_accuracy.png",
    dpi=300
)
plt.show()

# 16. FINAL SUMMARY
print("HYBRID CNN-ViT V2 TRAINING COMPLETED")
print("=" * 55)
print("Best validation Macro F1:", best_f1)
print("Best epoch:", best_epoch)
print(
    "Checkpoint:",
    os.path.join(
        CHECKPOINT_DIR,
        "best_hybrid_v2.pth"
    )
)