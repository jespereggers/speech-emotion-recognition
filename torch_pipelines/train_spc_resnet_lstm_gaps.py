import os
import json
import argparse
from pathlib import Path
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch_pipelines.dataset_spec_folder import index_specs, SpecFolderDataset
from torch_pipelines.models_spec import SpecResnetLSTMGAPS
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df
from torch_pipelines.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def forward_kwargs_fn(batch):
    return {}


def make_augment(spec_time_mask=12, spec_freq_mask=4, noise_std=0.008, gain_min=0.85, gain_max=1.15, p=0.4):
    def _aug(spec):
        # spec: [1, H, W]
        if random.random() > p:
            return spec
        x = spec.clone()
        # random gain
        gain = random.uniform(gain_min, gain_max)
        x = x * gain
        # additive noise
        noise = torch.randn_like(x) * noise_std
        x = x + noise
        _, H, W = x.shape
        # time masking
        if W > 1 and spec_time_mask > 0:
            t = random.randint(1, min(spec_time_mask, W))
            t0 = random.randint(0, W - t)
            x[:, :, t0:t0 + t] = 0.0
        # freq masking
        if H > 1 and spec_freq_mask > 0:
            f = random.randint(1, min(spec_freq_mask, H))
            f0 = random.randint(0, H - f)
            x[:, f0:f0 + f, :] = 0.0
        return x
    return _aug


def main(
    specs_dir: str,
    model_out: str,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = 4,
    metrics_out=None,
    use_pretrained: bool = True,
):
    set_seed(42)
    spec_dir = os.path.abspath(specs_dir)

    # 1) Manifest filter (only ids present in manifest)
    project_root = Path(__file__).resolve().parent.parent
    manifest = load_labels_df(os.path.join(project_root, "internal_data/manifest.csv"))
    allowed_ids = set(manifest["id"].tolist())

    df = index_specs(Path(spec_dir), allowed_ids=allowed_ids)
    if df.empty:
        raise RuntimeError(f"No spectrogram .pt files found in {spec_dir}")
    labels = sorted(df["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    train_df, val_df, test_df, _ = stratified_splits(df[["filepath", "label"]], seed=42)

    aug = make_augment()
    train_ds = SpecFolderDataset(train_df, label2idx, transform=aug)
    val_ds   = SpecFolderDataset(val_df, label2idx)
    test_ds  = SpecFolderDataset(test_df, label2idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False, persistent_workers=(num_workers > 0))

    # 2) Model
    device = pick_device()
    model = SpecResnetLSTMGAPS(
        n_classes=len(labels),
        attn_hidden=128,
        mlp_hidden=128,
        lstm_hidden=128,
        pretrained=use_pretrained,
        dropout=0.30,
    ).to(device)

    # 3) Loss / opt
    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # 4) Train/eval
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    print(f"[INFO] Training spc_resnet_lstm_gaps (pretrained={use_pretrained}) on spectrograms in {spec_dir}")
    metrics = train_eval_loop(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        label_names=labels,
        model_out=model_out,
        epochs=epochs,
        device=device,
        forward_kwargs_fn=forward_kwargs_fn,
    )

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_pipelines")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--specs_dir", "--embeddings-dir", dest="specs_dir", required=True,
                   help="Folder containing precomputed log-mel spectrograms")
    p.add_argument("--model_out", default=os.path.join(root, "models/spc_resnet_lstm_gaps.pth"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    p.add_argument("--no_pretrained", action="store_true", help="Disable pretrained torchvision weights")
    args = p.parse_args()
    main(use_pretrained=not args.no_pretrained, **{k: v for k, v in vars(args).items() if k != "no_pretrained"})

