import os
import random
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, balanced_accuracy_score
import joblib

from torch_routes.dataset_w2v_precomputed import PrecomputedWav2VecDataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean(dim=2)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(2)


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class AttentiveStatsPooling(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.att = nn.Conv1d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        # attention weights over time
        a = self.att(x)
        a = torch.softmax(a, dim=2)
        # weighted mean
        mean = torch.sum(a * x, dim=2)
        # weighted std
        mean_sq = torch.sum(a * (x ** 2), dim=2)
        var = torch.clamp(mean_sq - mean ** 2, min=1e-5)
        std = torch.sqrt(var)
        return torch.cat([mean, std], dim=1)


class W2VTCNASP(nn.Module):
    def __init__(self, in_channels=768, hidden=256, n_classes=4, kernel_size=5, dilations=(1, 2, 4, 8), dropout=0.1, se=True):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, hidden, kernel_size=1)
        self.blocks = nn.ModuleList([
            ResidualTCNBlock(hidden, kernel_size=kernel_size, dilation=d, dropout=dropout)
            for d in dilations
        ])
        self.se = SEBlock(hidden) if se else nn.Identity()
        self.pool = AttentiveStatsPooling(hidden)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        x = self.proj(x)
        for b in self.blocks:
            x = b(x)
        x = self.se(x)
        x = self.pool(x)
        x = self.fc(x)
        return x


def collate_fn(batch):
    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    X = torch.stack(xs, dim=0)
    y = torch.tensor(ys, dtype=torch.long)
    return X, y


def time_mask_inplace(x: torch.Tensor, max_width: int = 20, p: float = 0.5):
    # x: [B, C, T]
    if p <= 0 or max_width <= 0:
        return
    B, C, T = x.shape
    for i in range(B):
        if random.random() < p:
            w = random.randint(1, min(max_width, T))
            start = random.randint(0, T - w)
            x[i, :, start:start + w] = 0.0


def mixup(X, y, alpha=0.2):
    if alpha <= 0:
        return X, y, None
    lam = np.random.beta(alpha, alpha)
    indices = torch.randperm(X.size(0))
    X_mix = lam * X + (1 - lam) * X[indices]
    y_a, y_b = y, y[indices]
    return X_mix, y_a, (y_b, lam)


def main(labels_csv: str,
         cache_dir: str,
         model_out: str,
         epochs: int = 30,
         batch_size: int = 32,
         lr: float = 1e-3,
         target_frames: int = 320,
         num_workers: int = 4,
         hidden: int = 256,
         kernel_size: int = 5,
         dilations: str = "1,2,4,8",
         dropout: float = 0.1,
         label_smoothing: float = 0.05,
         mixup_alpha: float = 0.2,
         mixup_prob: float = 0.3,
         time_mask_prob: float = 0.5,
         time_mask_width: int = 20,
         warmup_epochs: int = 1,
         patience: int = 5):
    set_seed(42)
    os.makedirs(os.path.dirname(model_out), exist_ok=True)

    df = pd.read_csv(labels_csv)
    if 'filepath' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'filepath'})
    project_root = os.path.abspath(__file__).split("/torch_routes")[0]
    def _resolve_path(p: str) -> str:
        if os.path.isabs(p):
            return p if os.path.exists(p) else os.path.join(project_root, p.lstrip('/'))
        return os.path.join(project_root, p)
    df['filepath'] = df['filepath'].apply(_resolve_path)

    le = LabelEncoder()
    df['label_enc'] = le.fit_transform(df['label'])

    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_enc'])
    train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df['label_enc'])

    train_ds = PrecomputedWav2VecDataset(train_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)
    val_ds = PrecomputedWav2VecDataset(val_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)
    test_ds = PrecomputedWav2VecDataset(test_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                             num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))

    device = torch.device('cpu')
    n_classes = len(le.classes_)
    dilation_vals = tuple(int(x) for x in dilations.split(',')) if isinstance(dilations, str) else tuple(dilations)
    model = W2VTCNASP(in_channels=768, hidden=hidden, n_classes=n_classes, kernel_size=kernel_size, dilations=dilation_vals, dropout=dropout, se=True).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # LR schedule: cosine with optional warmup
    cosine_epochs = max(1, epochs - warmup_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=lr * 0.1)

    # Class weights
    classes_np = np.arange(n_classes)
    y_train_np = train_df['label_enc'].to_numpy()
    cw = compute_class_weight(class_weight='balanced', classes=classes_np, y=y_train_np)
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    best_val = -1.0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        # Warmup handling
        if epoch <= warmup_epochs:
            for g in optimizer.param_groups:
                g['lr'] = lr * float(epoch) / float(max(1, warmup_epochs))

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            # Augmentations
            time_mask_inplace(X, max_width=time_mask_width, p=time_mask_prob)

            use_mix = (random.random() < mixup_prob)
            if use_mix and X.size(0) > 1 and mixup_alpha > 0:
                X, y_a, mix = mixup(X, y, alpha=mixup_alpha)
                y_b, lam = mix
            else:
                y_a, y_b, lam = y, None, None

            optimizer.zero_grad()
            logits = model(X)
            if y_b is not None:
                loss = (lam * F.cross_entropy(logits, y_a, weight=class_weights, label_smoothing=label_smoothing)
                        + (1 - lam) * F.cross_entropy(logits, y_b, weight=class_weights, label_smoothing=label_smoothing))
            else:
                loss = F.cross_entropy(logits, y_a, weight=class_weights, label_smoothing=label_smoothing)

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * X.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # Step scheduler (after warmup)
        if epoch > warmup_epochs:
            scheduler.step()

        # Validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                logits = model(X)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(y.numpy().tolist())

        bal_acc = balanced_accuracy_score(y_true, y_pred)
        print(f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f} val_bal_acc={bal_acc:.4f}")

        if bal_acc > best_val:
            best_val = bal_acc
            epochs_no_improve = 0
            torch.save({'model_state_dict': model.state_dict(), 'le_classes': list(le.classes_)}, model_out)
            joblib.dump(le, model_out + ".label_encoder.joblib")
            print("Saved best model to", model_out)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (patience {patience})")
                break

    # Final Test
    checkpoint = torch.load(model_out, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            logits = model(X)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(y.numpy().tolist())

    print("Test Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=le.classes_))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    project_root = os.path.abspath(__file__).split("/torch_routes")[0]
    parser.add_argument("--labels_csv", default=os.path.join(project_root, "internal_data/labels.csv"))
    parser.add_argument("--cache_dir", default=os.path.join(project_root, "internal_data/w2v_cache"))
    parser.add_argument("--model_out", default=os.path.join(project_root, "torch_routes/models/w2v_cnn_tcnasp.pth"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target_frames", type=int, default=320)
    parser.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--dilations", type=str, default="1,2,4,8")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--mixup_prob", type=float, default=0.3)
    parser.add_argument("--time_mask_prob", type=float, default=0.5)
    parser.add_argument("--time_mask_width", type=int, default=20)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    main(labels_csv=args.labels_csv,
         cache_dir=args.cache_dir,
         model_out=args.model_out,
         epochs=args.epochs,
         batch_size=args.batch_size,
         lr=args.lr,
         target_frames=args.target_frames,
         num_workers=args.num_workers,
         hidden=args.hidden,
         kernel_size=args.kernel_size,
         dilations=args.dilations,
         dropout=args.dropout,
         label_smoothing=args.label_smoothing,
         mixup_alpha=args.mixup_alpha,
         mixup_prob=args.mixup_prob,
         time_mask_prob=args.time_mask_prob,
         time_mask_width=args.time_mask_width,
         warmup_epochs=args.warmup_epochs,
         patience=args.patience)
