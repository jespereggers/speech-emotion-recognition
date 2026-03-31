import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedAvgPool1D(nn.Module):
    """
    Masked average pooling over time.
    x:    [B, C, T]
    mask: [B, 1, T]  (True for valid frames)
    returns: [B, C]
    """
    def forward(self, x, mask):
        denom = mask.sum(dim=2).clamp(min=1)          # [B,1]
        mean = (x * mask).sum(dim=2) / denom          # [B,C]
        return mean

class W2VTemporalCNNAvgMasked(nn.Module):
    """
    Same conv trunk as stats model, but ends with masked average pooling
    instead of (mean,std). Output dim = hidden, not 2*hidden.
    """
    def __init__(self, in_channels=768, hidden=256, n_classes=4, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool  = MaskedAvgPool1D()
        self.fc    = nn.Linear(hidden, n_classes)

    def forward(self, x, mask):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(x, mask)   # [B, hidden]
        x = self.fc(x)
        return x

class MaskedStatsPool1D(nn.Module):
    """
    x:    [B, C, T]
    mask: [B, 1, T] (True for valid frames)
    returns: [B, 2*C] (mean and std across time with mask)
    """
    def forward(self, x, mask):
        # avoid all-false rows
        denom = mask.sum(dim=2).clamp(min=1)           # [B,1]
        mean = (x * mask).sum(dim=2) / denom           # [B,C]
        ex2  = (x.pow(2) * mask).sum(dim=2) / denom
        var  = (ex2 - mean.pow(2)).clamp(min=1e-12)
        std  = var.sqrt()                               # [B,C]
        return torch.cat([mean, std], dim=1)            # [B,2C]

class W2VTemporalCNNMasked(nn.Module):
    """
    Temporal CNN for variable-length wav2vec2 embeddings [B, 768, T].
    Two conv blocks + masked stats pooling + linear classifier.
    """
    def __init__(self, in_channels=768, hidden=256, n_classes=4, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool  = MaskedStatsPool1D()
        self.fc    = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, mask):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(x, mask)
        x = self.fc(x)
        return x

class MaskedAttentionPool1D(nn.Module):
    """
    Attention pooling over time with masking.
    x:    [B, C, T]
    mask: [B, 1, T] (True for valid frames)
    returns: [B, C] (weighted sum over time)
    """
    def __init__(self, in_channels: int, attn_hidden: int = 128):
        super().__init__()
        self.proj1 = nn.Conv1d(in_channels, attn_hidden, kernel_size=1)
        self.proj2 = nn.Conv1d(attn_hidden, 1, kernel_size=1)

    def forward(self, x, mask):
        # x: [B, C, T], mask: [B,1,T] (bool or numeric)
        h = torch.tanh(self.proj1(x))            # [B, H, T]
        logits = self.proj2(h).squeeze(1)        # [B, T]
        m = mask.squeeze(1)                      # [B, T]
        if m.dtype is not torch.bool:
            m = m > 0                            # ensure boolean mask
        logits = logits.masked_fill(~m, -1e9)
        attn = torch.softmax(logits, dim=1)      # [B, T]
        out = torch.sum(x * attn.unsqueeze(1), dim=2)  # [B, C]
        return out

class W2VTemporalCNNAttnMasked(nn.Module):
    """
    Temporal CNN with attention pooling over variable-length wav2vec2 embeddings.
    Uses masked attention pooling instead of mean/std.
    """
    def __init__(self, in_channels=768, hidden=256, n_classes=4, dropout=0.2, attn_hidden=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool  = MaskedAttentionPool1D(hidden, attn_hidden=attn_hidden)
        self.fc    = nn.Linear(hidden, n_classes)

    def forward(self, x, mask):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(x, mask)
        x = self.fc(x)
        return x


class Temp1DCNNGAP(nn.Module):
    """
    Temporal 1D CNN with global average pooling and MLP classifier head.
    Designed for precomputed wav2vec/Hubert embeddings without masks.
    """
    def __init__(self, in_channels=768, hidden=256, mlp_hidden=128, n_classes=4, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x, mask=None):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        z = self.gap(x).squeeze(-1)  # [B, hidden]
        z = F.relu(self.fc1(z))
        z = self.dropout(z)
        logits = self.fc2(z)
        return logits


class Temp1DCNNGAPS(nn.Module):
    """
    Temporal 1D CNN with global attention pooling (instead of avg) and MLP head.
    Designed for precomputed wav2vec/Hubert embeddings; accepts optional mask.
    """
    def __init__(self, in_channels=768, hidden=256, mlp_hidden=128, n_classes=4, dropout=0.2, attn_hidden=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool  = MaskedAttentionPool1D(hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x, mask=None):
        # x: [B, C, T]; mask: [B,1,T] or None
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        if mask is None:
            mask = torch.ones(x.size(0), 1, x.size(2), device=x.device, dtype=torch.bool)
        z = self.pool(x, mask)
        z = F.relu(self.fc1(z))
        z = self.dropout(z)
        logits = self.fc2(z)
        return logits


class Temp1DCNNLSTMGAPS(nn.Module):
    """
    Temporal 1D CNN trunk -> BiLSTM -> attention pooling -> MLP head.
    Designed for precomputed wav2vec/Hubert embeddings; accepts optional mask for attention.
    """
    def __init__(self, in_channels=768, hidden=256, lstm_hidden=256, mlp_hidden=128, n_classes=4, dropout=0.2, attn_hidden=128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(input_size=hidden, hidden_size=lstm_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.pool  = MaskedAttentionPool1D(in_channels=2 * lstm_hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(2 * lstm_hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def forward(self, x, mask=None):
        # x: [B, C, T]; mask: [B,1,T] or None
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = x.transpose(1, 2)  # [B, T, C]
        seq_out, _ = self.lstm(x)  # [B, T, 2*lstm_hidden]
        seq_out = self.dropout(seq_out)
        if mask is None:
            attn_mask = torch.ones(seq_out.size(0), 1, seq_out.size(1), device=seq_out.device, dtype=torch.bool)
        else:
            attn_mask = mask
        z = self.pool(seq_out.transpose(1, 2), attn_mask)  # pool expects [B,C,T]
        z = F.relu(self.fc1(z))
        z = self.dropout(z)
        logits = self.fc2(z)
        return logits
