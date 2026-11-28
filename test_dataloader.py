import torch
from utils.dataset import get_dataloaders
# Load DataLoaders
train_loader, val_loader, test_loader, classes = (
    get_dataloaders(batch_size=16)
)

print("Classes:", classes)
print("\nDataset sizes:")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))


# Get one batch
images, labels = next(iter(train_loader))

print("\nBatch verification:")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Labels:", labels)

print("\nImage dtype:", images.dtype)
print("Label dtype:", labels.dtype)

# Check model input dimensions
assert images.shape == (16, 3, 224, 224)
print("\nDataLoader working successfully!")