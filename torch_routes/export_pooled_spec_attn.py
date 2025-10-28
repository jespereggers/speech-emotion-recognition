import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from torch_routes.dataset_spec_precomputed import PrecomputedSpecDataset
from torch_routes.models_spec import SpecResnetAttn
from torch_routes.common.data_utils import load_labels_df, stratified_splits
from torch_routes.common.train_shared import set_seed, pick_device


def main(labels_csv: str, cache_dir: str, model_path: str, out_dir: str, batch_size: int = 64, num_workers: int = 4, attn_hidden: int = 128):
    set_seed(42)
    os.makedirs(out_dir, exist_ok=True)

    df = load_labels_df(labels_csv)
    train_df, val_df, test_df, le = stratified_splits(df, seed=42)
    label_names = list(le.classes_)

    train_ds = PrecomputedSpecDataset(train_df[['filepath','label']], cache_dir=cache_dir)
    val_ds   = PrecomputedSpecDataset(val_df[['filepath','label']],   cache_dir=cache_dir)
    test_ds  = PrecomputedSpecDataset(test_df[['filepath','label']],  cache_dir=cache_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = pick_device()
    checkpoint = torch.load(model_path, map_location="cpu")
    n_classes = len(checkpoint.get("label_names", label_names))
    model = SpecResnetAttn(n_classes=n_classes, attn_hidden=attn_hidden, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])  # weights for our modules
    model.eval().to(device)

    def embed_loader(loader):
        feats, ys = [], []
        with torch.no_grad():
            for X, y in loader:
                z = model.pooled_forward(X.to(device)).cpu().numpy()
                feats.append(z)
                ys.append(y.numpy())
        return np.concatenate(feats, axis=0), np.concatenate(ys, axis=0)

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
    p.add_argument("--cache_dir",  default=os.path.join(root, "internal_data/spec_cache"))
    p.add_argument("--model_path", default=os.path.join(root, "models/serm_spec_attn.pth"))
    p.add_argument("--out_dir",    default=os.path.join(root, "internal_data/pooled_spec_attn"))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    p.add_argument("--attn_hidden", type=int, default=128)
    args = p.parse_args()
    main(**vars(args))

