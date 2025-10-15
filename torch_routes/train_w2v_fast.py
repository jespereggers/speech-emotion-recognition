import os
import random
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, balanced_accuracy_score
from torch.utils.data import DataLoader
import joblib
import numpy as np

from torch_routes.dataset_w2v_precomputed import PrecomputedWav2VecDataset


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StatsPool1D(nn.Module):
    """Compute mean and standard deviation over time axis for [B, C, T]."""

    def forward(self, x):  # x: [B, C, T]
        mean = x.mean(dim=2)
        std = x.std(dim=2)
        return torch.cat([mean, std], dim=1)  # [B, 2C]


class W2VTemporalCNN(nn.Module):
    """
    A small temporal CNN operating on wav2vec embeddings [B, 768, T].
    Uses a couple of 1D conv blocks followed by statistics pooling.
    """

    def __init__(self, in_channels=768, hidden=256, n_classes=4, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.pool = StatsPool1D()
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):  # x: [B, C(=768), T]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(x)  # [B, 2*hidden]
        x = self.fc(x)
        return x


def collate_fn(batch):
    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    X = torch.stack(xs, dim=0)  # [B, C, T]
    y = torch.tensor(ys, dtype=torch.long)
    return X, y


def main(labels_csv: str,
         cache_dir: str,
         model_out: str,
         epochs: int = 25,
         batch_size: int = 32,
         lr: float = 1e-3,
         target_frames: int = 200,
         num_workers: int = 4):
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

    # splits
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_enc'])
    train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df['label_enc'])

    # datasets
    train_ds = PrecomputedWav2VecDataset(train_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)
    val_ds = PrecomputedWav2VecDataset(val_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)
    test_ds = PrecomputedWav2VecDataset(test_df[['filepath', 'label']], cache_dir=cache_dir, target_frames=target_frames, as_channels_first=True)

    # dataloaders (CPU friendly settings)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                             num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))

    device = torch.device("cpu")  # CPU-only per user constraint
    n_classes = len(le.classes_)
    model = W2VTemporalCNN(in_channels=768, hidden=256, n_classes=n_classes, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # class weights (balanced)
    classes = np.arange(n_classes)
    y_train = train_df['label_enc'].to_numpy()
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * X.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        # validation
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
            torch.save({'model_state_dict': model.state_dict(), 'le_classes': list(le.classes_)}, model_out)
            joblib.dump(le, model_out + ".label_encoder.joblib")
            print("Saved best model to", model_out)

    # final test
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
    parser.add_argument("--model_out", default=os.path.join(project_root, "torch_routes/models/w2v_cnn_fast.pth"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target_frames", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    args = parser.parse_args()

    main(labels_csv=args.labels_csv,
         cache_dir=args.cache_dir,
         model_out=args.model_out,
         epochs=args.epochs,
         batch_size=args.batch_size,
         lr=args.lr,
         target_frames=args.target_frames,
         num_workers=args.num_workers)
