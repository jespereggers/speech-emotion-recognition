# /home/jesper/vocal-emo-classifiers/torch_routes/common/train_shared.py
import os, random, numpy as np, torch
from sklearn.utils.class_weight import compute_class_weight
from torch_routes.common.eval_utils import evaluate_predictions

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def compute_balanced_ce_weight(y_train, n_classes, device):
    classes = np.arange(n_classes)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return torch.tensor(cw, dtype=torch.float32, device=device)

def train_eval_loop(
    model, optimizer, criterion,
    train_loader, val_loader, test_loader,
    label_names, model_out, epochs=25, device=None,
    forward_kwargs_fn=lambda batch: {},   # for passing masks or extra args
):
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    device = device or pick_device()
    best_val = -1.0

    for epoch in range(1, epochs + 1):
        # ---------- TRAIN ----------
        model.train()
        running = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            X, y, *rest = batch
            X, y = X.to(device), y.to(device)
            extra = forward_kwargs_fn((X, y, *rest))
            logits = model(X, **extra) if extra else model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * X.size(0)
        train_loss = running / len(train_loader.dataset)

        # ---------- VAL ----------
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                X, y, *rest = batch
                X = X.to(device)
                extra = forward_kwargs_fn((X, y, *rest))
                logits = model(X, **extra) if extra else model(X)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_pred += preds.tolist()
                y_true += y.numpy().tolist()
        bal_acc, _ = evaluate_predictions(y_true, y_pred, label_names)
        print(f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f} val_bal_acc={bal_acc:.4f}")

        if bal_acc > best_val:
            best_val = bal_acc
            torch.save({"model_state_dict": model.state_dict(),
                        "label_names": list(label_names)}, model_out)
            print("Saved best model to", model_out)

    # ---------- TEST ----------
    checkpoint = torch.load(model_out, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in test_loader:
            X, y, *rest = batch
            X = X.to(device)
            extra = forward_kwargs_fn((X, y, *rest))
            logits = model(X, **extra) if extra else model(X)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred += preds.tolist()
            y_true += y.numpy().tolist()
    bal_acc, report = evaluate_predictions(y_true, y_pred, label_names)
    print("\n=== Final Evaluation ===")
    print(f"Test Balanced Accuracy: {bal_acc:.4f}")
    print(report)
    return bal_acc
