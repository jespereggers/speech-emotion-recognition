import os
import json
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch_pipelines.dataset_w2v_embed_folder import index_embeddings, W2VFolderDataset
from torch_pipelines.models_w2v import Temp1DCNNLSTMGAPS
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df
from torch_pipelines.common.torch_helpers import collate_w2v_variable
from torch_pipelines.common.train_shared import (
    set_seed, pick_device, compute_balanced_ce_weight, train_eval_loop
)


def forward_kwargs_fn(batch):
    # batch = (X, y, mask); pass mask through for attention pooling
    _, _, mask = batch
    return {"mask": mask}


def main(
    embeddings_dir: str,
    model_out: str,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = 0,
    metrics_out=None,
):
    set_seed(42)
    emb_dir = os.path.abspath(embeddings_dir)

    # project root for manifest resolution
    project_root = Path(__file__).resolve().parent.parent

    # 1) Load manifest to restrict to known ids
    manifest = load_labels_df(os.path.join(project_root, "internal_data/manifest.csv"))
    allowed_ids = set(manifest["id"].tolist())

    # 2) Load embedding config (if present) and index embeddings
    cfg_path = Path(emb_dir) / "config.json"
    emb_cfg = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            emb_cfg = json.load(f)
    last_n = emb_cfg.get("last_n") if emb_cfg else None

    df = index_embeddings(Path(emb_dir), last_n=last_n, allowed_ids=allowed_ids)
    if df.empty:
        raise RuntimeError(f"No embedding .pt files found in {emb_dir}")
    labels = sorted(df["label"].unique())
    label2idx = {l: i for i, l in enumerate(labels)}

    df_splits = stratified_splits(df[["filepath", "label"]], seed=42)
    train_df, val_df, test_df, _ = df_splits

    train_ds = W2VFolderDataset(train_df, label2idx)
    val_ds   = W2VFolderDataset(val_df, label2idx)
    test_ds  = W2VFolderDataset(test_df, label2idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_w2v_variable, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_w2v_variable, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collate_w2v_variable, num_workers=num_workers,
                              pin_memory=False, persistent_workers=(num_workers > 0))

    # 2) Model
    device = pick_device()
    model = Temp1DCNNLSTMGAPS(in_channels=768, hidden=256, lstm_hidden=256, mlp_hidden=128, n_classes=len(labels), dropout=0.3).to(device)

    # 3) Loss / opt
    y_train_enc = train_df["label"].map(label2idx).to_numpy()
    class_w = compute_balanced_ce_weight(y_train_enc, len(labels), device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # 4) Train/eval
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    print(f"[INFO] Training 1d_cnn_lstm_gaps on embeddings in {emb_dir}")
    if emb_cfg:
        print(f"[INFO] Embedding config: {emb_cfg}")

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
    p.add_argument("--embeddings_dir", required=True, help="Folder containing precomputed wav2vec/Hubert embeddings")
    p.add_argument("--model_out", default=os.path.join(root, "models/1d_cnn_lstm_gaps.pth"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--metrics_out", default=None)
    args = p.parse_args()
    main(**vars(args))
