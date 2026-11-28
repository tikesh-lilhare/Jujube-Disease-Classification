import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Custom CNN Convolution Block
class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # Residual connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return F.relu(out)

# 2. Custom CNN Feature Extractor
class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.stage1 = ConvBlock(32, 32)
        self.stage2 = ConvBlock(32, 64, stride=2)
        self.stage3 = ConvBlock(64, 128, stride=2)
        self.stage4 = ConvBlock(128, 256, stride=2)

    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4

# 3. Multi-Scale Feature Fusion
class MultiScaleFusion(nn.Module):

    def __init__(self, embed_dim=256):
        super().__init__()

        # Project every CNN stage to 64 channels
        self.proj1 = nn.Conv2d(32, 64, 1)
        self.proj2 = nn.Conv2d(64, 64, 1)
        self.proj3 = nn.Conv2d(128, 64, 1)
        self.proj4 = nn.Conv2d(256, 64, 1)

        self.fusion = nn.Sequential(
            nn.Conv2d(256, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, features):
        f1, f2, f3, f4 = features
        target_size = f4.shape[-2:]
        f1 = F.adaptive_avg_pool2d(
            self.proj1(f1), target_size
        )
        f2 = F.adaptive_avg_pool2d(
            self.proj2(f2), target_size
        )
        f3 = F.adaptive_avg_pool2d(
            self.proj3(f3), target_size
        )
        f4 = self.proj4(f4)
        combined = torch.cat(
            [f1, f2, f3, f4],
            dim=1
        )
        return self.fusion(combined)
    
# 4. Custom Multi-Head Self Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)

        self.projection = nn.Linear(embed_dim, embed_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, N, C = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B, N, 3,
            self.num_heads,
            self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        attention = (q @ k.transpose(-2, -1)) * (
            self.head_dim ** -0.5
        )
        attention = attention.softmax(dim=-1)
        attention = self.attention_dropout(attention)
        out = attention @ v
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.projection(out)
        return self.output_dropout(out)


# 5. Custom Transformer Encoder Block
class TransformerBlock(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=4,
        mlp_dim=1024,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)

        self.attention = MultiHeadAttention(
            embed_dim, num_heads, dropout
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# 6. Complete JHCT-Net Architecture
class JHCTNet(nn.Module):

    def __init__(
        self,
        num_classes=5,
        embed_dim=256,
        num_heads=4,
        num_layers=4,
        dropout=0.1
    ):
        super().__init__()

        # Custom CNN
        self.cnn = CustomCNN()

        # Multi-scale fusion
        self.fusion = MultiScaleFusion(embed_dim)

        # CLS token
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # 14 x 14 = 196 image tokens + CLS
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, 197, embed_dim)
        )

        # Custom Transformer
        self.transformer = nn.Sequential(
            *[
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    embed_dim * 4,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        nn.init.trunc_normal_(
            self.cls_token, std=0.02
        )
        nn.init.trunc_normal_(
            self.pos_embedding, std=0.02
        )

    def forward(self, x):

        # CNN feature extraction
        features = self.cnn(x)

        # Multi-scale feature fusion
        x = self.fusion(features)

        # Convert feature maps into tokens
        x = x.flatten(2).transpose(1, 2)

        # Add CLS token
        cls = self.cls_token.expand(
            x.shape[0], -1, -1
        )

        x = torch.cat([cls, x], dim=1)

        # Positional embedding
        x = x + self.pos_embedding

        # Transformer processing
        x = self.transformer(x)

        # Classification
        x = self.norm(x[:, 0])
        return self.classifier(x)

# 7. Model Testing
if __name__ == "__main__":
    model = JHCTNet(num_classes=5)
    dummy = torch.randn(2, 3, 224, 224)
    output = model(dummy)

    print("Input shape:", dummy.shape)
    print("Output shape:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )
    print("Total parameters:", total_params)
    print("JHCT-Net created successfully!")
