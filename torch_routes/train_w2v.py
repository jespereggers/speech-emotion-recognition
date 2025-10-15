import os
import random
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, balanced_accuracy_score
import joblib

from torch_routes.dataset_w2v import Wav2VecDataset
from torch_routes.wav2vec_encoder import Wav2VecEncoder

# small CNN for embeddings
import torch.nn as nn
import torch.nn.functional as F

encoder = Wav2VecEncoder()

class W2VCNN(nn.Module):
    def __init__(self, n_classes, in_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.fc = nn.Linear(32 * 8 * 8, n_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

# reproducibility
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def collate_fn(batch):
    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    X = torch.stack(xs, dim=0)
    y = torch.tensor(ys, dtype=torch.long)
    return X, y

def main(labels_csv, model_out, epochs=25, batch_size=16, lr=1e-3):
    set_seed(42)
    os.makedirs(os.path.dirname(model_out), exist_ok=True)

    df = pd.read_csv(labels_csv)
    if 'filepath' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'filepath'})

    df['filepath'] = df['filepath'].apply(lambda p: os.path.join(os.getcwd(), p)
                                          if not os.path.isabs(p) else p)

    le = LabelEncoder()
    df['label_enc'] = le.fit_transform(df['label'])

    # split
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_enc'])
    train_df, val_df = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df['label_enc'])

    project_path = os.path.abspath(__file__).split("/torch_routes")[0]
    cache_dir = project_path + "/internal_data/w2v_cache"

    train_ds = Wav2VecDataset(train_df[['filepath', 'label']], encoder=encoder, cache_dir=cache_dir)
    val_ds = Wav2VecDataset(val_df[['filepath', 'label']], encoder=encoder, cache_dir=cache_dir)
    test_ds = Wav2VecDataset(test_df[['filepath', 'label']], encoder=encoder, cache_dir=cache_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    n_classes = len(le.classes_)
    model = W2VCNN(n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X.size(0)
        train_loss /= len(train_loader.dataset)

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
            torch.save({'model_state_dict': model.state_dict(),
                        'le_classes': list(le.classes_)}, model_out)
            joblib.dump(le, model_out + ".label_encoder.joblib")
            print("Saved best model to", model_out)

    # final test evaluation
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
    print("START")
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--labels_csv", default="internal_data/labels.csv")
    p.add_argument("--model_out", default="torch_routes/models/w2v_cnn.pth")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=16)
    args = p.parse_args()
    main(args.labels_csv, args.model_out, epochs=args.epochs, batch_size=args.batch_size)