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
