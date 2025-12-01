import os
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from torch_routes.dataset_waveform_manifest import WaveformManifestDataset
from torch_routes.models_wav2vec_ft import Wav2Vec2AttnClassifier
from torch_routes.common.data_utils import stratified_splits, load_labels_df
from torch_routes.common.torch_helpers import collate_waveform_pad
from torch_routes.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def forward_kwargs_fn(batch):
    # batch = (wav, y, lengths); pass lengths to model for masking
    _, _, lengths = batch
    return {"lengths": lengths}


def main(
    model_out: str,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 2e-5,
    num_workers: int = 0,
    metrics_out=None,
):
    set_seed(42)

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / "internal_data" / "manifest.csv"
    manifest = load_labels_df(str(manifest_path))
    labels = sorted(manifest["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    df_splits = stratified_splits(manifest[["filepath", "label"]], seed=42)
    train_df, val_df, test_df, _ = df_splits

    train_ds = WaveformManifestDataset(train_df, label2idx)
    val_ds   = WaveformManifestDataset(val_df, label2idx)
    test_ds  = WaveformManifestDataset(test_df, label2idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_waveform_pad, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_waveform_pad, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_waveform_pad, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))

    device = pick_device()
    model = Wav2Vec2AttnClassifier(n_classes=len(labels), dropout=0.3, attn_hidden=128, mlp_hidden=128).to(device)

    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    print(f"[INFO] Fine-tuning 1d_cnn_gaps_ft on waveforms from manifest: {manifest_path}")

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
            import json
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_routes")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--model_out", default=os.path.join(root, "models/1d_cnn_gaps_ft.pth"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
