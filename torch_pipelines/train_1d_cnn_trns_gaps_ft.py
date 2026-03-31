import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from torch_pipelines.dataset_waveform_manifest import WaveformManifestDataset
from torch_pipelines.models_wav2vec_ft import Wav2Vec2CNNTransformerAttnClassifier
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df
from torch_pipelines.common.torch_helpers import collate_waveform_pad
from torch_pipelines.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def forward_kwargs_fn(batch):
    _, _, lengths = batch
    return {"lengths": lengths}


def _build_dataset_boost_sampler(train_df, emodb_boost: float = 2.5):
    if "dataset" not in train_df.columns or emodb_boost <= 1.0:
        if "dataset" not in train_df.columns:
            return None, None
    ds_norm = train_df["dataset"].fillna("").astype(str).str.strip().str.lower().str.replace("-", "", regex=False)
    ds_counts = ds_norm.value_counts().to_dict()
    if not ds_counts:
        return None, None
    weights = []
    emodb_count = 0
    for dataset in ds_norm.tolist():
        # Equalize corpora contribution first, then optionally favor German EmoDB.
        w = 1.0 / max(1, int(ds_counts.get(dataset, 1)))
        if "emodb" in dataset:
            w *= float(emodb_boost)
            emodb_count += 1
        weights.append(w)
    if not weights:
        return None, None
    sampler = WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )
    info = {
        "emodb_boost": float(emodb_boost),
        "emodb_train_samples": int(emodb_count),
        "total_train_samples": int(len(weights)),
        "dataset_counts": {str(k): int(v) for k, v in ds_counts.items()},
    }
    return sampler, info


def main(
    embeddings_dir: str,
    model_out: str,
    epochs: int = 20,
    batch_size: int = 4,
    head_lr: float = 2e-4,
    encoder_lr: float = 5e-6,
    weight_decay: float = 1e-3,
    num_workers: int = 0,
    metrics_out=None,
    train_crop_seconds: float = 3.0,
    eval_max_seconds: float = 6.0,
    emodb_boost: float = 2.5,
    label_smoothing: float = 0.05,
):
    set_seed(42)

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = project_root / "internal_data" / "manifest.csv"
    manifest = load_labels_df(str(manifest_path))
    labels = sorted(manifest["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    # embeddings_dir is used as encoder-config source (config.json), not for cached features.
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
    if eval_max_seconds is not None:
        eval_max_seconds = float(eval_max_seconds)
        if trim_s is None:
            trim_s = eval_max_seconds
        else:
            trim_s = min(float(trim_s), eval_max_seconds)
    enc_name = (enc_cfg.get("encoder") or cfg_path.parent.name).lower()

    split_df = manifest[[c for c in manifest.columns if c in ["filepath", "label", "dataset", "origin", "id"]]].copy()
    if "filepath" not in split_df.columns or "label" not in split_df.columns:
        split_df = manifest[["filepath", "label"]].copy()
    train_df, val_df, test_df, _ = stratified_splits(split_df, seed=42)

    train_ds = WaveformManifestDataset(
        train_df, label2idx,
        target_sr=target_sr,
        trim_seconds=trim_s,
        augment=True,
        random_crop_seconds=train_crop_seconds,
        gain_db=6.0,
        noise_prob=0.6,
        noise_std_max=0.012,
    )
    val_ds = WaveformManifestDataset(val_df, label2idx, target_sr=target_sr, trim_seconds=trim_s)
    test_ds = WaveformManifestDataset(test_df, label2idx, target_sr=target_sr, trim_seconds=trim_s)

    sampler, sampler_info = _build_dataset_boost_sampler(train_df, emodb_boost=emodb_boost)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_waveform_pad,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_waveform_pad, num_workers=num_workers,
        pin_memory=False, persistent_workers=(num_workers > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_waveform_pad, num_workers=num_workers,
        pin_memory=False, persistent_workers=(num_workers > 0)
    )

    device = pick_device()
    model_cfg = {
        "proj_dim": 192,
        "hidden": 192,
        "trns_heads": 4,
        "trns_layers": 1,
        "mlp_hidden": 128,
        "attn_hidden": 128,
        "dropout": 0.30,
        "last_n_layers": 4,
        "time_mask_prob": 0.35,
        "time_mask_width": 8,
        "chan_mask_prob": 0.25,
        "chan_mask_width": 16,
    }
    model = Wav2Vec2CNNTransformerAttnClassifier(
        n_classes=len(labels),
        encoder_name=enc_name,
        **model_cfg,
    ).to(device)

    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    try:
        criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=float(label_smoothing))
    except TypeError:
        criterion = nn.CrossEntropyLoss(weight=class_w)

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
    print(f"[INFO] Fine-tuning 1d_cnn_trns_gaps_ft on waveforms from manifest: {manifest_path}")
    print(f"[INFO] Encoder config ({cfg_path}): {enc_cfg}")
    print(
        f"[INFO] Training config: epochs={epochs}, batch_size={batch_size}, "
        f"encoder_lr={encoder_lr}, head_lr={head_lr}, train_crop_seconds={train_crop_seconds}, "
        f"eval_max_seconds={eval_max_seconds}, label_smoothing={label_smoothing}"
    )
    if sampler_info:
        print(f"[INFO] Dataset sampler boost: {sampler_info}")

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

    if os.path.exists(model_out):
        checkpoint = torch.load(model_out, map_location="cpu")
        checkpoint.setdefault("meta", {})
        checkpoint["meta"].update({
            "encoder_name": enc_name,
            "encoder_config": enc_cfg,
            "sample_rate": target_sr,
            "trim_seconds": trim_s,
            "model_cfg": model_cfg,
            "train_crop_seconds": train_crop_seconds,
            "eval_max_seconds": eval_max_seconds,
            "emodb_boost": emodb_boost,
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
    p.add_argument("--model_out", default=os.path.join(root, "models/1d_cnn_trns_gaps_ft.pth"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--head_lr", type=float, default=2e-4)
    p.add_argument("--encoder_lr", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    p.add_argument("--train_crop_seconds", type=float, default=3.0)
    p.add_argument("--eval_max_seconds", type=float, default=6.0)
    p.add_argument("--emodb_boost", type=float, default=2.5)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    args = p.parse_args()
    main(**vars(args))
