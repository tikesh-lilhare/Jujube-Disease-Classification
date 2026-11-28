
import torch
import torch.nn as nn


# ============================================
# 1. PATCH EMBEDDING
# ============================================

class PatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=256
    ):

        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size

        self.num_patches = (
            image_size // patch_size
        ) ** 2

        patch_dim = (
            patch_size * patch_size * in_channels
        )

        # Project flattened image patches
        self.projection = nn.Linear(
            patch_dim,
            embed_dim
        )

    def forward(self, x):

        B, C, H, W = x.shape

        if H != self.image_size or W != self.image_size:
            raise ValueError(
                f"Expected image size {self.image_size}x"
                f"{self.image_size}, received {H}x{W}"
            )

        P = self.patch_size

        # Divide image into patches
        x = x.unfold(2, P, P).unfold(3, P, P)

        # Shape:
        # B, C, grid_h, grid_w, P, P

        x = x.permute(0, 2, 3, 1, 4, 5)

        # Flatten individual patches
        x = x.reshape(
            B,
            self.num_patches,
            -1
        )

        # Linear patch projection
        x = self.projection(x)

        return x


# ============================================
# 2. CUSTOM MULTI-HEAD SELF ATTENTION
# ============================================

class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.head_dim = embed_dim // num_heads

        self.scale = self.head_dim ** -0.5

        # Combined Query, Key and Value projection
        self.qkv = nn.Linear(
            embed_dim,
            embed_dim * 3
        )

        # Output projection
        self.projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.attention_dropout = nn.Dropout(dropout)

        self.projection_dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, N, C = x.shape

        # Generate Query, Key and Value
        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B,
            N,
            3,
            self.num_heads,
            self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        # Calculate attention scores
        attention = (
            q @ k.transpose(-2, -1)
        ) * self.scale

        attention = torch.softmax(
            attention,
            dim=-1
        )

        attention = self.attention_dropout(
            attention
        )

        # Apply attention to values
        x = attention @ v

        # Combine attention heads
        x = x.transpose(1, 2).reshape(
            B,
            N,
            C
        )

        # Final projection
        x = self.projection(x)

        x = self.projection_dropout(x)

        return x


# ============================================
# 3. FEED FORWARD NETWORK
# ============================================

class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        mlp_dim=512,
        dropout=0.1
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(embed_dim, mlp_dim),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(mlp_dim, embed_dim),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)


# ============================================
# 4. TRANSFORMER ENCODER BLOCK
# ============================================

class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        mlp_dim=512,
        dropout=0.1
    ):

        super().__init__()

        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)

        # Multi-head self-attention
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        # Feed-forward network
        self.mlp = FeedForwardNetwork(
            embed_dim=embed_dim,
            mlp_dim=mlp_dim,
            dropout=dropout
        )

    def forward(self, x):

        # Attention with residual connection
        x = x + self.attention(
            self.norm1(x)
        )

        # Feed-forward with residual connection
        x = x + self.mlp(
            self.norm2(x)
        )

        return x


# ============================================
# 5. CUSTOM TRANSFORMER BASELINE
# ============================================

class CustomTransformerBaseline(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=5,
        embed_dim=256,
        num_heads=8,
        depth=4,
        mlp_dim=512,
        dropout=0.1
    ):

        super().__init__()

        # Patch embedding
        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim
        )

        num_patches = (
            self.patch_embedding.num_patches
        )

        # Learnable CLS token
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # Learnable positional embedding
        self.pos_embedding = nn.Parameter(
            torch.zeros(
                1,
                num_patches + 1,
                embed_dim
            )
        )

        self.embedding_dropout = nn.Dropout(
            dropout
        )

        # Transformer encoder blocks
        self.transformer_blocks = nn.ModuleList([

            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout
            )

            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(
            embed_dim
        )

        # Classification head
        self.classifier = nn.Sequential(

            nn.Linear(embed_dim, 128),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(128, num_classes)
        )

        # Parameter initialization
        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02
        )

        nn.init.trunc_normal_(
            self.pos_embedding,
            std=0.02
        )

    def forward(self, x):

        # Step 1: Convert images into patch embeddings
        x = self.patch_embedding(x)

        B = x.shape[0]

        # Step 2: Add CLS token
        cls_tokens = self.cls_token.expand(
            B, -1, -1
        )

        x = torch.cat(
            (cls_tokens, x),
            dim=1
        )

        # Step 3: Add positional embeddings
        x = x + self.pos_embedding

        x = self.embedding_dropout(x)

        # Step 4: Transformer encoder
        for block in self.transformer_blocks:

            x = block(x)

        # Step 5: Final normalization
        x = self.final_norm(x)

        # Step 6: Extract CLS token
        cls_output = x[:, 0]

        # Step 7: Classification
        output = self.classifier(cls_output)

        return output


# ============================================
# 6. MODEL TESTING
# ============================================

if __name__ == "__main__":

    model = CustomTransformerBaseline(
        image_size=224,
        patch_size=16,
        num_classes=5,
        embed_dim=256,
        num_heads=8,
        depth=4,
        mlp_dim=512,
        dropout=0.1
    )

    # Dummy input
    dummy_input = torch.randn(
        2, 3, 224, 224
    )

    # Forward pass
    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)

    print("Output shape:", output.shape)

    print(
        "Number of patches:",
        model.patch_embedding.num_patches
    )

    # Count parameters
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    print(
        "\nCustom Transformer model "
        "created successfully!"
    )
