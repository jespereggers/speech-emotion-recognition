import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch_routes.dataset_w2v_precomputed import PrecomputedWav2VecDataset
from torch_routes.models_w2v import W2VTemporalCNNMasked
from torch_routes.common.data_utils import load_labels_df, stratified_splits
from torch_routes.common.torch_helpers import collate_w2v_variable
from torch_routes.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)

def forward_kwargs_fn(batch):
    """
    Pass the time mask into the model for masked pooling.
    batch is (X, y, mask) after collate_w2v_variable.
    """
    X, y, mask = batch
    return {"mask": mask.to(X.device)}

def main(
    labels_csv: str,
    cache_dir: str,
    model_out: str,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = 4,
    last_n: int = 4,
    metrics_out=None,
):
    set_seed(42)

    # 1) Load labels & splits (reused across routes)
    df = load_labels_df(labels_csv)
    train_df, val_df, test_df, le = stratified_splits(df, seed=42)
    n_classes = len(le.classes_)

    # 2) Datasets (variable-length .pt with {"emb","T"})
    train_ds = PrecomputedWav2VecDataset(train_df[['filepath', 'label']], cache_dir=cache_dir, last_n=last_n)
    val_ds   = PrecomputedWav2VecDataset(val_df[['filepath', 'label']],   cache_dir=cache_dir, last_n=last_n)
    test_ds  = PrecomputedWav2VecDataset(test_df[['filepath', 'label']],  cache_dir=cache_dir, last_n=last_n)

    # 3) DataLoaders with variable-length collate (pads + builds mask)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_w2v_variable, num_workers=num_workers,
        pin_memory=False, persistent_workers=(num_workers > 0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_w2v_variable, num_workers=num_workers,
        pin_memory=False, persistent_workers=(num_workers > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_w2v_variable, num_workers=num_workers,
        pin_memory=False, persistent_workers=(num_workers > 0)
    )

    # 4) Device + model (temporal CNN + Masked Stats Pooling)
    device = pick_device()
    model = W2VTemporalCNNMasked(in_channels=768, hidden=256, n_classes=n_classes, dropout=0.2).to(device)

    # 5) Balanced class weights (stable across routes)
    y_train_enc = train_df['label'].map({l: i for i, l in enumerate(le.classes_)}).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 6) Shared training/eval loop
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    metrics = train_eval_loop(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        label_names=le.classes_,
        model_out=model_out,
        epochs=epochs,
        device=device,
        forward_kwargs_fn=forward_kwargs_fn,  # <- supplies mask into the model
    )

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_routes")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--labels_csv", default=os.path.join(root, "internal_data/manifest.csv"))
    p.add_argument("--cache_dir",  default=os.path.join(root, "internal_data/w2v_cache"))
    p.add_argument("--model_out",  default=os.path.join(root, "torch_routes/models/w2v_cnn_fast_varlen.pth"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    p.add_argument("--last_n", type=int, default=4)
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
