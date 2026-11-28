
import torch
import torch.nn as nn

from models.hybrid_models import CustomCNN, MultiScaleFusion


class CustomCNNBaseline(nn.Module):

    def __init__(self, num_classes=5, dropout=0.3):
        super().__init__()

        # Custom CNN feature extractor
        self.cnn = CustomCNN()

        # Multi-scale feature fusion
        self.fusion = MultiScaleFusion(
            embed_dim=256
        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        # Extract CNN features
        features = self.cnn(x)
        # Combine multi-scale features
        x = self.fusion(features)
        # Global Average Pooling
        x = self.global_pool(x)
        # Flatten
        x = torch.flatten(x, 1)
        # Classification
        output = self.classifier(x)
        return output


if __name__ == "__main__":
    model = CustomCNNBaseline(num_classes=5)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    total_params = sum(
        p.numel() for p in model.parameters()
    )
    print("Total parameters:", total_params)
    print("Custom CNN Baseline created successfully!")
