import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch_pipelines.dataset_smile_features import index_smile_features, SmileFeatureDataset
from torch_pipelines.models_smile import SmileMLP
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df
from torch_pipelines.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def main(
    embeddings_dir: str,
    model_out: str,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    num_workers: int = 0,
    metrics_out=None,
):
    set_seed(42)
    emb_dir = os.path.abspath(embeddings_dir)
    project_root = Path(__file__).resolve().parent.parent

    # 1) Load manifest to restrict to known ids
    manifest = load_labels_df(os.path.join(project_root, "internal_data/manifest.csv"))
    if "id" not in manifest.columns:
        raise ValueError("manifest.csv must contain an 'id' column for smile_mlp training")
    allowed_ids = set(manifest["id"].tolist())

    # 2) Load embedding config (if present) and index features
    cfg_path = Path(emb_dir) / "config.json"
    emb_cfg = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            emb_cfg = json.load(f)

    df = index_smile_features(Path(emb_dir), allowed_ids=allowed_ids)
    if df.empty:
        raise RuntimeError(f"No feature .pt files found in {emb_dir}")

    # Enforce manifest-only labels (ignore labels stored inside feature files)
    manifest_labels = manifest[["id", "label"]].drop_duplicates("id")
    df = df.merge(manifest_labels, on="id", how="inner", suffixes=("", "_manifest"))
    if df.empty:
        raise RuntimeError("No features matched manifest ids; check embeddings_dir and manifest.csv")
    if "label_manifest" in df.columns:
        df["label"] = df["label_manifest"]
        df = df.drop(columns=["label_manifest"], errors="ignore")

    missing_features = len(allowed_ids) - df["id"].nunique()
    if missing_features > 0:
        print(f"[WARN] Missing features for {missing_features} manifest ids in {emb_dir}")

    if "dim" in df.columns and not df["dim"].isna().all():
        dim_counts = df["dim"].value_counts()
        input_dim = int(dim_counts.idxmax())
        if len(dim_counts) > 1:
            df = df[df["dim"] == input_dim].reset_index(drop=True)
            print(f"[WARN] Mixed feature dimensions; using dim={input_dim} ({len(df)} samples)")
    else:
        sample_blob = torch.load(df.iloc[0]["filepath"], map_location="cpu")
        sample_feat = sample_blob.get("feat")
        if sample_feat is None:
            sample_feat = sample_blob.get("emb")
        if sample_feat is None:
            raise ValueError("Could not infer feature dimension from sample")
        input_dim = int(sample_feat.numel())

    labels = sorted(df["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    train_df, val_df, test_df, _ = stratified_splits(df[["filepath", "label"]], seed=42)

    train_ds = SmileFeatureDataset(train_df, label2idx)
    val_ds   = SmileFeatureDataset(val_df, label2idx)
    test_ds  = SmileFeatureDataset(test_df, label2idx)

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
    model = SmileMLP(in_dim=input_dim, hidden=256, mlp_hidden=128, n_classes=len(labels), dropout=0.3).to(device)

    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    print(f"[INFO] Training smile_mlp on features in {emb_dir}")
    if emb_cfg:
        print(f"[INFO] Feature config: {emb_cfg}")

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
    )

    # ensure input_dim is stored in the checkpoint for prediction
    checkpoint = torch.load(model_out, map_location="cpu")
    checkpoint.setdefault("input_dim", input_dim)
    torch.save(checkpoint, model_out)

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_pipelines")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings_dir", required=True, help="Folder containing precomputed openSMILE features")
    p.add_argument("--model_out", default=os.path.join(root, "models/smile_mlp.pth"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
