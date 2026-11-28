import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

# Import your custom model
from models.hybrid_models import JHCTNet

# Import DataLoaders
from utils.dataset import get_dataloaders

# 1. CONFIGURATION
EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.01
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Using device:", device)

# 2. LOAD DATASET
train_loader, val_loader, test_loader, classes = (
    get_dataloaders(batch_size=BATCH_SIZE)
)

num_classes = len(classes)

print("\nClasses:", classes)
print("Number of classes:", num_classes)

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Testing images:", len(test_loader.dataset))

# 3. INITIALIZE MODEL
model = JHCTNet(
    num_classes=num_classes
).to(device)

total_parameters = sum(
    p.numel() for p in model.parameters()
)
print("\nTotal model parameters:", total_parameters)

# 4. LOSS FUNCTION
# Calculate class weights from training labels
class_counts = torch.bincount(
    torch.tensor(train_loader.dataset.targets),
    minlength=num_classes
).float()
class_weights = (
    class_counts.sum() /
    (num_classes * class_counts)
)
class_weights = class_weights.to(device)
criterion = nn.CrossEntropyLoss(
    weight=class_weights
)
print("\nClass weights:", class_weights)

# 5. OPTIMIZER AND SCHEDULER
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)

# 6. TRAINING HISTORY
history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": []
}
best_f1 = -1.0

# 7. TRAINING LOOP
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    train_predictions = []
    train_labels = []
    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs, dim=1
        )

        train_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        train_labels.extend(
            labels.detach().cpu().tolist()
        )

    train_loss = (
        running_loss / len(train_loader.dataset)
    )

    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )

    # 8. VALIDATION

    model.eval()

    val_running_loss = 0.0

    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_running_loss += (
                loss.item() * images.size(0)
            )

            predictions = torch.argmax(
                outputs, dim=1
            )

            val_predictions.extend(
                predictions.cpu().tolist()
            )

            val_labels.extend(
                labels.cpu().tolist()
            )

    val_loss = (
        val_running_loss / len(val_loader.dataset)
    )

    val_accuracy = accuracy_score(
        val_labels,
        val_predictions
    )

    val_macro_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )

    # 9. SAVE TRAINING HISTORY
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_accuracy"].append(
        val_accuracy
    )

    history["val_macro_f1"].append(
        val_macro_f1
    )



    # 10. PRINT EPOCH RESULTS
    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")

    print(f"Validation Macro F1: {val_macro_f1:.4f}")


   
    # 11. SAVE BEST MODEL
    
    if val_macro_f1 > best_f1:

        best_f1 = val_macro_f1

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
                "best_hybrid_model.pth"
            )
        )

        print("Best model saved!")


    # Update learning rate
    scheduler.step()

# 12. SAVE TRAINING HISTORY


with open(
    "training_history.csv",
    "w",
    newline=""
) as file:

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



# 13. PLOT TRAINING GRAPHS


epochs_range = range(1, EPOCHS + 1)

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

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid()

plt.savefig("loss_graph.png")
plt.show()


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

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")

plt.legend()
plt.grid()

plt.savefig("accuracy_graph.png")
plt.show()


print("\nTraining completed!")
print("Best Validation Macro F1:", best_f1)
print("Best model: checkpoints/best_hybrid_model.pth")