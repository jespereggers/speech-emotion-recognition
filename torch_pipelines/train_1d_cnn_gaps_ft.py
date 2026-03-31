import os
import json
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from torch_pipelines.dataset_waveform_manifest import WaveformManifestDataset
from torch_pipelines.models_wav2vec_ft import Wav2Vec2AttnClassifier
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df
from torch_pipelines.common.torch_helpers import collate_waveform_pad
from torch_pipelines.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def forward_kwargs_fn(batch):
    # batch = (wav, y, lengths); pass lengths to model for masking
    _, _, lengths = batch
    return {"lengths": lengths}


def main(
    embeddings_dir: str,
    model_out: str,
    epochs: int = 30,
    batch_size: int = 4,
    head_lr: float = 3e-5,
    encoder_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    num_workers: int = 0,
    metrics_out=None,
):
    set_seed(42)

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / "internal_data" / "manifest.csv"
    manifest = load_labels_df(str(manifest_path))
    labels = sorted(manifest["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    # Load encoder config from embeddings_dir/config.json
    cfg_path = Path(embeddings_dir)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    if cfg_path.is_dir():
        cfg_path = cfg_path / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Encoder config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        enc_cfg = json.load(f)

    target_sr = int(enc_cfg.get("sample_rate", 16000))
    trim_s = enc_cfg.get("trim_seconds", None)

    enc_name = enc_cfg.get("encoder") or cfg_path.parent.name
    enc_name = enc_name.lower()

    df_splits = stratified_splits(manifest[["filepath", "label"]], seed=42)
    train_df, val_df, test_df, _ = df_splits

    train_ds = WaveformManifestDataset(train_df, label2idx, target_sr=target_sr, trim_seconds=trim_s)
    val_ds   = WaveformManifestDataset(val_df, label2idx, target_sr=target_sr, trim_seconds=trim_s)
    test_ds  = WaveformManifestDataset(test_df, label2idx, target_sr=target_sr, trim_seconds=trim_s)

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
    model = Wav2Vec2AttnClassifier(
        n_classes=len(labels), dropout=0.3, attn_hidden=128, mlp_hidden=128,
        encoder_name=enc_name, unfreeze_last=4,
    ).to(device)

    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    # separate LR for encoder vs. head for stability and best accuracy on larger datasets
    enc_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(param)
        else:
            head_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": encoder_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    print(f"[INFO] Fine-tuning 1d_cnn_gaps_ft on waveforms from manifest: {manifest_path}")
    print(f"[INFO] Encoder config ({cfg_path}): {enc_cfg}")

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

    # stash encoder metadata into checkpoint via train_eval_loop save path
    if os.path.exists(model_out):
        checkpoint = torch.load(model_out, map_location="cpu")
        checkpoint.setdefault("meta", {})
        checkpoint["meta"].update({
            "encoder_name": enc_name,
            "encoder_config": enc_cfg,
            "sample_rate": target_sr,
            "trim_seconds": trim_s,
        })
        torch.save(checkpoint, model_out)

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_pipelines")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings_dir", required=True, help="Folder with encoder config.json (e.g., hbr_default)")
    p.add_argument("--model_out", default=os.path.join(root, "models/1d_cnn_gaps_ft.pth"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--head_lr", type=float, default=3e-5)
    p.add_argument("--encoder_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
