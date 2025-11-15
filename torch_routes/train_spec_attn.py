import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch_routes.dataset_spec_precomputed import PrecomputedSpecDataset
from torch_routes.models_spec import SpecResnetAttn
from torch_routes.common.data_utils import load_labels_df, stratified_splits
from torch_routes.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def main(labels_csv: str, cache_dir: str, model_out: str,
         epochs: int = 15, batch_size: int = 32, lr: float = 1e-3,
         num_workers: int = 4, attn_hidden: int = 128, pretrained: bool = False,
         metrics_out=None):
    set_seed(42)

    df = load_labels_df(labels_csv)
    train_df, val_df, test_df, le = stratified_splits(df, seed=42)
    n_classes = len(le.classes_)

    train_ds = PrecomputedSpecDataset(train_df[['filepath','label']], cache_dir=cache_dir)
    val_ds   = PrecomputedSpecDataset(val_df[['filepath','label']],   cache_dir=cache_dir)
    test_ds  = PrecomputedSpecDataset(test_df[['filepath','label']],  cache_dir=cache_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False,
                              persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False,
                              persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False,
                              persistent_workers=(num_workers > 0))

    device = pick_device()
    model = SpecResnetAttn(n_classes=n_classes, attn_hidden=attn_hidden, pretrained=pretrained, dropout=0.2).to(device)

    y_train_enc = train_df['label'].map({l:i for i,l in enumerate(le.classes_)}).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    # Train using shared loop; no extra forward kwargs needed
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
    )

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_routes")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--labels_csv", default=os.path.join(root, "internal_data/manifest.csv"))
    p.add_argument("--cache_dir",  default=os.path.join(root, "internal_data/spec_cache"))
    p.add_argument("--model_out",  default=os.path.join(root, "models/serm_spec_attn.pth"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 2))
    p.add_argument("--attn_hidden", type=int, default=128)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
