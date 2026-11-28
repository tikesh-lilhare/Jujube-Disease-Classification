
import torch
import torch.nn as nn

from torchvision.models import (
    vit_b_16,
    ViT_B_16_Weights
)

# Import your existing CNN and fusion modules
from models.hybrid_models import (
    CustomCNN,
    MultiScaleFusion
)

# HYBRID CNN - PRETRAINED ViT V2
class HybridCNNViT(nn.Module):

    def __init__(
        self,
        num_classes=5,
        dropout=0.3,
        pretrained=True
    ):

        super().__init__()

        # ----------------------------------
        # 1. EXISTING CUSTOM CNN
        # ----------------------------------

        self.cnn = CustomCNN()

        # ----------------------------------
        # 2. EXISTING MULTI-SCALE FUSION
        # ----------------------------------

        self.fusion = MultiScaleFusion(
            embed_dim=256
        )

        # ----------------------------------
        # 3. PRETRAINED VISION TRANSFORMER
        # ----------------------------------

        weights = (
            ViT_B_16_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )

        vit = vit_b_16(weights=weights)

        # Reuse pretrained Transformer encoder
        self.vit_encoder = vit.encoder

        # Reuse pretrained CLS token
        self.cls_token = nn.Parameter(
            vit.class_token.detach().clone()
        )

        # ----------------------------------
        # 4. CNN TO ViT FEATURE PROJECTION
        # ----------------------------------

        self.feature_projection = nn.Sequential(

            nn.Linear(256, 768),

            nn.LayerNorm(768),

            nn.GELU()

        )

        # ----------------------------------
        # 5. CLASSIFICATION HEAD
        # ----------------------------------

        self.classifier = nn.Sequential(

            nn.LayerNorm(768),

            nn.Linear(768, 256),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(256, num_classes)

        )

        # Initially freeze pretrained encoder
        self.set_vit_trainable(
            last_n_blocks=0
        )


    # ======================================
    # CONTROL ViT TRAINABLE PARAMETERS
    # ======================================

    def set_vit_trainable(self, last_n_blocks=0):

        # Freeze complete pretrained encoder
        for param in self.vit_encoder.parameters():

            param.requires_grad = False

        # Unfreeze selected final Transformer blocks
        if last_n_blocks > 0:

            total_blocks = len(
                self.vit_encoder.layers
            )

            if last_n_blocks > total_blocks:
                raise ValueError(
                    "Invalid number of ViT blocks"
                )

            for block in self.vit_encoder.layers[
                total_blocks - last_n_blocks:
            ]:

                for param in block.parameters():

                    param.requires_grad = True

            # Unfreeze final encoder normalization
            for param in self.vit_encoder.ln.parameters():

                param.requires_grad = True


    # ======================================
    # FORWARD PROPAGATION
    # ======================================

    def forward(self, x):

        # Step 1: Custom CNN feature extraction
        features = self.cnn(x)

        # Step 2: Multi-scale feature fusion
        x = self.fusion(features)

        # Expected shape: B, 256, 14, 14
        if x.shape[1:] != (256, 14, 14):

            raise ValueError(
                f"Expected CNN feature shape "
                f"(256, 14, 14), received {x.shape[1:]}"
            )

        # Step 3: Convert feature maps into tokens
        x = x.flatten(2).transpose(1, 2)

        # Shape: B, 196, 256

        # Step 4: Project CNN tokens to ViT dimension
        x = self.feature_projection(x)

        # Shape: B, 196, 768

        # Step 5: Add pretrained CLS token
        cls_tokens = self.cls_token.expand(
            x.shape[0], -1, -1
        )

        x = torch.cat(
            [cls_tokens, x],
            dim=1
        )

        # Shape: B, 197, 768

        # Step 6: Pretrained ViT encoder
        x = self.vit_encoder(x)

        # Step 7: Extract CLS representation
        x = x[:, 0]

        # Step 8: Classification
        output = self.classifier(x)

        return output


# ==========================================
# MODEL TESTING
# ==========================================

if __name__ == "__main__":

    model = HybridCNNViT(
        num_classes=5,
        pretrained=True
    )

    dummy_input = torch.randn(
        2, 3, 224, 224
    )

    model.eval()

    with torch.inference_mode():

        output = model(dummy_input)

    print("Input shape:", dummy_input.shape)

    print("Output shape:", output.shape)

    print(
        "Number of ViT encoder blocks:",
        len(model.vit_encoder.layers)
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    print(
        "\nHybrid CNN-ViT V2 "
        "created successfully!"
    )
