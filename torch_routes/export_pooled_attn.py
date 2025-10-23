import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from torch_routes.dataset_w2v_precomputed import PrecomputedWav2VecDataset
from torch_routes.models_w2v import W2VTemporalCNNAttnMasked
from torch_routes.common.data_utils import load_labels_df, stratified_splits
from torch_routes.common.torch_helpers import collate_w2v_variable
from torch_routes.common.train_shared import set_seed, pick_device


@torch.no_grad()
def pooled_forward(model: W2VTemporalCNNAttnMasked, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Replicate model forward up to attention pooling to get [B, hidden]
    x = torch.relu(model.bn1(model.conv1(X)))
    x = torch.relu(model.bn2(model.conv2(x)))
    x = model.dropout(x)
    z = model.pool(x, mask)
    return z


def main(labels_csv: str, cache_dir: str, model_path: str, out_dir: str, batch_size: int = 64, num_workers: int = 4):
    set_seed(42)
    os.makedirs(out_dir, exist_ok=True)

    df = load_labels_df(labels_csv)
    train_df, val_df, test_df, le = stratified_splits(df, seed=42)
    label_names = list(le.classes_)

    train_ds = PrecomputedWav2VecDataset(train_df[['filepath','label']], cache_dir=cache_dir, last_n=4)
    val_ds   = PrecomputedWav2VecDataset(val_df[['filepath','label']],   cache_dir=cache_dir, last_n=4)
    test_ds  = PrecomputedWav2VecDataset(test_df[['filepath','label']],  cache_dir=cache_dir, last_n=4)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_w2v_variable, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_w2v_variable, num_workers=num_workers)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_w2v_variable, num_workers=num_workers)

    device = pick_device()
    # load model and checkpoint
    checkpoint = torch.load(model_path, map_location="cpu")
    n_classes = len(checkpoint.get("label_names", label_names))
    model = W2VTemporalCNNAttnMasked(in_channels=768, hidden=256, n_classes=n_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"]) 
    model.eval()

    def embed_loader(loader):
        feats, ys = [], []
        for X, y, mask in loader:
            X = X.to(device)
            mask = mask.to(device)
            z = pooled_forward(model, X, mask).cpu().numpy()
            feats.append(z)
            ys.append(y.numpy())
        X_all = np.concatenate(feats, axis=0)
        y_all = np.concatenate(ys, axis=0)
        return X_all, y_all

    X_tr, y_tr = embed_loader(train_loader)
    X_va, y_va = embed_loader(val_loader)
    X_te, y_te = embed_loader(test_loader)

    np.savez(os.path.join(out_dir, "train.npz"), X=X_tr, y=y_tr, label_names=np.array(label_names, dtype=object))
    np.savez(os.path.join(out_dir, "val.npz"),   X=X_va, y=y_va, label_names=np.array(label_names, dtype=object))
    np.savez(os.path.join(out_dir, "test.npz"),  X=X_te, y=y_te, label_names=np.array(label_names, dtype=object))
    print(f"Saved pooled features to {out_dir}")


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_routes")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--labels_csv", default=os.path.join(root, "internal_data/manifest.csv"))
    p.add_argument("--cache_dir",  default=os.path.join(root, "internal_data/w2v_cache"))
    p.add_argument("--model_path", default=os.path.join(root, "models/serm_w2v_attn.pth"))
    p.add_argument("--out_dir",    default=os.path.join(root, "internal_data/pooled_attn"))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    args = p.parse_args()
    main(**vars(args))

