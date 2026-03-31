import torch
import torch.nn as nn
import torch.nn.functional as F


class SmileMLP(nn.Module):
    """
    MLP classifier for fixed-length openSMILE feature vectors.
    """
    def __init__(self, in_dim: int, hidden: int = 256, mlp_hidden: int = 128, n_classes: int = 4, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, mlp_hidden)
        self.fc3 = nn.Linear(mlp_hidden, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)
