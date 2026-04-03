import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.models import resnet18
    _HAS_TORCHVISION = True
except Exception:
    _HAS_TORCHVISION = False


class SpecAttentionPool2D(nn.Module):
    """
    Spatial attention pooling over 2D feature maps.
    x: [B, C, H, W] -> returns [B, C]
    """
    def __init__(self, in_channels: int, attn_hidden: int = 128):
        super().__init__()
        self.proj1 = nn.Conv2d(in_channels, attn_hidden, kernel_size=1)
        self.proj2 = nn.Conv2d(attn_hidden, 1, kernel_size=1)

    def forward(self, x):
        h = torch.tanh(self.proj1(x))          # [B, Hh, H, W]
        logits = self.proj2(h)                 # [B, 1, H, W]
        logits = logits.flatten(2)             # [B, 1, H*W]
        attn = torch.softmax(logits, dim=2)    # [B, 1, H*W]
        x_flat = x.flatten(2)                  # [B, C, H*W]
        out = torch.sum(x_flat * attn, dim=2)  # [B, C]
        return out


class SpecResidualBlock2D(nn.Module):
    """
    Basic 2D residual block for compact spectrogram backbones.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        z = F.relu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        z = z + identity
        return F.relu(z)


class SpecResnetGAPS(nn.Module):
    """
    Spectrogram 2D CNN with attention pooling.
    Backbone: ResNet18-style trunk (torchvision if available), first conv adjusted to 1 channel.
    """
    def __init__(self, n_classes: int, attn_hidden: int = 128, pretrained: bool = False, dropout: float = 0.2):
        super().__init__()
        if _HAS_TORCHVISION:
            # Newer torchvision uses weights arg; pretrained handled by weights=None/DEFAULT
            try:
                from torchvision.models import ResNet18_Weights
                weights = ResNet18_Weights.DEFAULT if pretrained else None
                backbone = resnet18(weights=weights)
            except Exception:
                backbone = resnet18(pretrained=pretrained)
        else:
            # Minimal fallback: small conv stack
            backbone = None

        self.use_tv = _HAS_TORCHVISION and backbone is not None

        if self.use_tv:
            # Adapt first conv to 1-channel input
            conv1 = backbone.conv1
            new_conv1 = nn.Conv2d(1, conv1.out_channels, kernel_size=conv1.kernel_size,
                                  stride=conv1.stride, padding=conv1.padding, bias=False)
            with torch.no_grad():
                if conv1.weight.shape[1] == 3:
                    new_conv1.weight[:] = conv1.weight.mean(dim=1, keepdim=True)
                else:
                    new_conv1.weight[:] = conv1.weight
            backbone.conv1 = new_conv1

            # Use layers up to the final conv (exclude avgpool/fc)
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            feat_channels = backbone.fc.in_features  # 512 for resnet18
        else:
            # Fallback small CNN
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            )
            feat_channels = 128

        self.dropout = nn.Dropout(dropout)
        self.pool = SpecAttentionPool2D(feat_channels, attn_hidden=attn_hidden)
        self.fc = nn.Linear(feat_channels, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        h = self.pool(z)
        logits = self.fc(h)
        return logits

    @torch.no_grad()
    def pooled_forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        h = self.pool(z)
        return h


class SpecCNNGAP(nn.Module):
    """
    Simple 2D CNN trunk with global average pooling and MLP head.
    Intended for fixed-size log-mel spectrogram tensors [B,1,H,W].
    """
    def __init__(self, n_classes: int, hidden: int = 128, mlp_hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        pooled = self.gap(z).flatten(1)  # [B, hidden]
        h = F.relu(self.fc1(pooled))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SpecCNNGAPS(nn.Module):
    """
    2D CNN trunk with global attention pooling (instead of GAP) and MLP head.
    Intended for fixed-size log-mel spectrogram tensors [B,1,H,W].
    """
    def __init__(self, n_classes: int, hidden: int = 128, mlp_hidden: int = 128, dropout: float = 0.3, attn_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = SpecAttentionPool2D(hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        h = self.pool(z)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SequenceAttentionPool1D(nn.Module):
    """
    Attention pooling over sequence dimension (L).
    x: [B, L, D] -> returns [B, D]
    """
    def __init__(self, dim: int, attn_hidden: int = 128):
        super().__init__()
        self.proj1 = nn.Linear(dim, attn_hidden)
        self.proj2 = nn.Linear(attn_hidden, 1)

    def forward(self, x):
        h = torch.tanh(self.proj1(x))       # [B, L, Hh]
        logits = self.proj2(h).squeeze(-1)  # [B, L]
        attn = torch.softmax(logits, dim=1) # [B, L]
        out = torch.sum(x * attn.unsqueeze(-1), dim=1)  # [B, D]
        return out


class SpecResnetLSTMGAPS(nn.Module):
    """
    ResNet-style spectrogram trunk -> BiLSTM over time axis -> attention pooling -> MLP head.
    Designed to combine the stable deep residual backbone of SpecResnetGAPS with
    explicit temporal modeling, while keeping the rest comparable.
    Input: log-mel spectrograms [B, 1, H, W].
    """
    def __init__(
        self,
        n_classes: int,
        attn_hidden: int = 128,
        mlp_hidden: int = 128,
        lstm_hidden: int = 128,
        pretrained: bool = False,
        dropout: float = 0.3,
    ):
        super().__init__()

        if _HAS_TORCHVISION:
            try:
                from torchvision.models import ResNet18_Weights
                weights = ResNet18_Weights.DEFAULT if pretrained else None
                backbone = resnet18(weights=weights)
            except Exception:
                backbone = resnet18(pretrained=pretrained)
        else:
            backbone = None

        self.use_tv = _HAS_TORCHVISION and backbone is not None

        if self.use_tv:
            conv1 = backbone.conv1
            new_conv1 = nn.Conv2d(
                1,
                conv1.out_channels,
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=False,
            )
            with torch.no_grad():
                if conv1.weight.shape[1] == 3:
                    new_conv1.weight[:] = conv1.weight.mean(dim=1, keepdim=True)
                else:
                    new_conv1.weight[:] = conv1.weight
            backbone.conv1 = new_conv1

            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            feat_channels = backbone.fc.in_features  # 512
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            )
            feat_channels = 128

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=feat_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = SequenceAttentionPool1D(dim=2 * lstm_hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(2 * lstm_hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)          # [B, C, H', W']
        z = self.dropout(z)
        z = z.mean(dim=2)         # collapse frequency -> [B, C, W']
        seq = z.transpose(1, 2)   # [B, W', C]
        seq_out, _ = self.lstm(seq)  # [B, W', 2*lstm_hidden]
        seq_out = self.dropout(seq_out)
        h = self.pool(seq_out)    # [B, 2*lstm_hidden]
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits

    @torch.no_grad()
    def pooled_forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        z = z.mean(dim=2)
        seq = z.transpose(1, 2)
        seq_out, _ = self.lstm(seq)
        seq_out = self.dropout(seq_out)
        h = self.pool(seq_out)
        return h


class SpecCNNLSTMGAPS(nn.Module):
    """
    CNN trunk over spectrograms -> BiLSTM over time axis -> attention pooling -> MLP head.
    Designed for log-mel spectrograms [B,1,H,W].
    """
    def __init__(
        self,
        n_classes: int,
        hidden: int = 128,
        mlp_hidden: int = 128,
        lstm_hidden: int = 128,
        dropout: float = 0.3,
        attn_hidden: int = 128,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=hidden, hidden_size=lstm_hidden,
            num_layers=1, batch_first=True, bidirectional=True,
        )
        self.pool = SequenceAttentionPool1D(dim=2 * lstm_hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(2 * lstm_hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        # x: [B,1,H,W]
        z = self.stem(x)                     # [B, C, H', W']
        z = self.dropout(z)
        z = z.mean(dim=2)                    # [B, C, W']
        seq = z.transpose(1, 2)              # [B, W', C]
        seq_out, _ = self.lstm(seq)          # [B, W', 2*lstm_hidden]
        seq_out = self.dropout(seq_out)
        h = self.pool(seq_out)               # [B, 2*lstm_hidden]
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SpecCNNTRNSGAPS(nn.Module):
    """
    CNN trunk over spectrograms -> Transformer encoder over time axis -> attention pooling -> MLP head.
    Designed for log-mel spectrograms [B,1,H,W].
    """
    def __init__(
        self,
        n_classes: int,
        hidden: int = 128,
        mlp_hidden: int = 128,
        trns_dim: int = 256,
        trns_heads: int = 4,
        trns_layers: int = 2,
        dropout: float = 0.35,
        attn_hidden: int = 128,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, trns_dim) if trns_dim != hidden else nn.Identity()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=trns_dim,
            nhead=trns_heads,
            dim_feedforward=trns_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=trns_layers)
        self.pool = SequenceAttentionPool1D(dim=trns_dim, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(trns_dim, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def _positional_encoding(self, length: int, dim: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        if dim > 1:
            pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)

    def forward(self, x):
        z = self.stem(x)                    # [B, C, H', W']
        z = self.dropout(z)
        z = z.mean(dim=2)                   # [B, C, W']
        seq = z.transpose(1, 2)             # [B, W', C]
        seq = self.proj(seq)
        seq = seq + self._positional_encoding(seq.size(1), seq.size(2), seq.device)
        seq = self.dropout(seq)
        seq_out = self.encoder(seq)
        seq_out = self.dropout(seq_out)
        h = self.pool(seq_out)              # [B, trns_dim]
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits

    @torch.no_grad()
    def pooled_forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        z = z.mean(dim=2)
        seq = z.transpose(1, 2)
        seq = self.proj(seq)
        seq = seq + self._positional_encoding(seq.size(1), seq.size(2), seq.device)
        seq_out = self.encoder(seq)
        h = self.pool(seq_out)
        return h


class SpecCNNDeepGAPS(nn.Module):
    """
    Deep plain CNN (no residual skips) with ~20 conv layers, attention pooling, and MLP head.
    Intended to isolate depth effects versus skip connections.
    """
    def __init__(self, n_classes: int, mlp_hidden: int = 128, dropout: float = 0.35, attn_hidden: int = 128):
        super().__init__()
        layers = []
        # conv1-3
        in_ch, out_ch = 1, 32
        for _ in range(3):
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2))
        # conv4-6
        out_ch = 64
        for _ in range(3):
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2))
        # conv7-10
        out_ch = 128
        for _ in range(4):
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2))
        # conv11-15
        out_ch = 256
        for _ in range(5):
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2))
        # conv16-20
        for _ in range(5):
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
        self.stem = nn.Sequential(*layers)

        self.dropout = nn.Dropout(dropout)
        self.pool = SpecAttentionPool2D(out_ch, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(out_ch, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        h = self.pool(z)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SpecCNNMidGAPS(nn.Module):
    """
    Medium-depth plain CNN with attention pooling (GAPS) and MLP head.

    This is intended to be as close as possible to SpecCNNGAPS, but with a deeper
    convolutional stem (n=8 conv layers instead of 3) while keeping pooling,
    channel widths, dropout, and head identical.
    """
    def __init__(self, n_classes: int, hidden: int = 128, mlp_hidden: int = 128, dropout: float = 0.3, attn_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            # stage 1 (keep first pool position)
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            # stage 2 (keep second pool position)
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.MaxPool2d(2),
            # stage 3 (no extra pooling vs SpecCNNGAPS)
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = SpecAttentionPool2D(hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.dropout(z)
        h = self.pool(z)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SpecCNNResGAPS(nn.Module):
    """
    Shallow (3-block) CNN with residual-style skips between blocks, attention pooling, and MLP head.
    Mirrors SpecCNNGAPS capacity but adds skip connections to isolate their impact.
    """
    def __init__(self, n_classes: int, hidden: int = 128, mlp_hidden: int = 128, dropout: float = 0.3, attn_hidden: int = 128):
        super().__init__()
        # three conv blocks, with matching channels for skip addition
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
        )
        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(dropout)
        self.attn_pool = SpecAttentionPool2D(hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        # block1 with skip (identity since channels match after first conv)
        z1 = self.block1(x)                     # [B,32,H,W]
        z1 = z1 + 0  # identity skip (same shape)
        z1p = self.pool1(z1)                    # [B,32,H/2,W/2]

        # block2 with skip
        z2 = self.block2(z1p)                   # [B,32,H/2,W/2]
        z2 = z2 + z1p                           # residual add
        z2p = self.pool2(z2)                    # [B,32,H/4,W/4]

        # block3 (channels increase, no direct skip add)
        z3 = self.block3(z2p)                   # [B,hidden,H/4,W/4]

        z = self.dropout(z3)
        h = self.attn_pool(z)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits


class SpecResNetSmallGAPS(nn.Module):
    """
    Compact ResNet-style spectrogram model with a small residual backbone,
    attention pooling, and an MLP head.

    This is intentionally deeper and more ResNet-like than SpecCNNResGAPS,
    while remaining much smaller than the full ResNet18-based variant.
    """
    def __init__(self, n_classes: int, mlp_hidden: int = 128, dropout: float = 0.35, attn_hidden: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.layer1 = nn.Sequential(
            SpecResidualBlock2D(16, 16, stride=1),
            SpecResidualBlock2D(16, 16, stride=1),
        )
        self.layer2 = nn.Sequential(
            SpecResidualBlock2D(16, 32, stride=2),
            SpecResidualBlock2D(32, 32, stride=1),
        )
        self.layer3 = nn.Sequential(
            SpecResidualBlock2D(32, 64, stride=2),
            SpecResidualBlock2D(64, 64, stride=1),
        )
        self.dropout = nn.Dropout(dropout)
        self.pool = SpecAttentionPool2D(64, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(64, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x):
        z = self.stem(x)
        z = self.layer1(z)
        z = self.layer2(z)
        z = self.layer3(z)
        z = self.dropout(z)
        h = self.pool(z)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        logits = self.fc2(h)
        return logits
