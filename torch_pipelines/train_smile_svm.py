import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, classification_report
import joblib

from torch_pipelines.dataset_smile_features import index_smile_features
from torch_pipelines.common.data_utils import stratified_splits, load_labels_df


def _load_feature_vec(path: str) -> np.ndarray:
    blob = torch.load(path, map_location="cpu")
    feat = blob.get("feat")
    if feat is None:
        feat = blob.get("emb")
    if feat is None:
        raise ValueError(f"Missing feature tensor in {path}")
    return feat.float().view(-1).numpy()


def _load_matrix(paths: list[str]) -> np.ndarray:
    feats = [_load_feature_vec(p) for p in paths]
    return np.stack(feats, axis=0)


def main(
    embeddings_dir: str,
    model_out: str,
    metrics_out=None,
    num_workers=None,
):
    emb_dir = os.path.abspath(embeddings_dir)
    project_root = Path(__file__).resolve().parent.parent

    # 1) Load manifest ids (no bench leakage)
    manifest = load_labels_df(os.path.join(project_root, "internal_data/manifest.csv"))
    if "id" not in manifest.columns:
        raise ValueError("manifest.csv must contain an 'id' column for smile_svm training")
    allowed_ids = set(manifest["id"].tolist())

    bench_path = os.path.join(project_root, "internal_data/bench.csv")
    if os.path.exists(bench_path):
        bench_df = load_labels_df(bench_path)
        if "id" not in bench_df.columns:
            raise ValueError("bench.csv must contain an 'id' column for smile_svm benchmarking")
        bench_ids = set(bench_df["id"].tolist())
        overlap = allowed_ids & bench_ids
        if overlap:
            sample = sorted(list(overlap))[:5]
            raise RuntimeError(
                "manifest.csv and bench.csv are not disjoint; "
                f"overlap count={len(overlap)} (e.g., {sample}). "
                "Regenerate manifest/bench to avoid leakage."
            )

    # 2) Index features and enforce manifest-only labels
    df = index_smile_features(Path(emb_dir), allowed_ids=allowed_ids)
    if df.empty:
        raise RuntimeError(f"No feature .pt files found in {emb_dir}")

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

    # 3) split
    train_df, val_df, test_df, _ = stratified_splits(df[["filepath", "label", "id"]], seed=42)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].astype(str))
    y_val = le.transform(val_df["label"].astype(str))
    y_test = le.transform(test_df["label"].astype(str))
    label_names = list(le.classes_)

    X_train = _load_matrix(train_df["filepath"].tolist())
    X_val = _load_matrix(val_df["filepath"].tolist())
    X_test = _load_matrix(test_df["filepath"].tolist())

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )),
    ])

    clf.fit(X_train, y_train)

    # Validation
    y_val_pred = clf.predict(X_val)
    val_bal_acc = balanced_accuracy_score(y_val, y_val_pred)
    print(f"[INFO] Validation balanced accuracy: {val_bal_acc:.4f}")

    # Test
    y_test_pred = clf.predict(X_test)
    test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)
    report_text = classification_report(y_test, y_test_pred, target_names=label_names)
    report_dict = classification_report(y_test, y_test_pred, target_names=label_names, output_dict=True)

    print("\n=== Final Evaluation ===")
    print(f"Test Balanced Accuracy: {test_bal_acc:.4f}")
    print(report_text)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "label_encoder": le,
            "label_names": label_names,
            "input_dim": int(X_train.shape[1]),
        },
        model_out,
    )

    if metrics_out:
        metrics = {
            "history": [
                {
                    "epoch": 1,
                    "train_loss": 0.0,
                    "val_bal_acc": float(val_bal_acc),
                }
            ],
            "best_val_bal_acc": float(val_bal_acc),
            "test_balanced_accuracy": float(test_bal_acc),
            "test_classification_report": report_dict,
            "test_classification_report_text": report_text,
        }
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root = os.path.abspath(__file__).split("/torch_pipelines")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings_dir", required=True, help="Folder containing precomputed openSMILE features")
    p.add_argument("--model_out", default=os.path.join(root, "models/smile_svm.joblib"))
    p.add_argument("--metrics_out", default=None)
    p.add_argument("--num_workers", default="0", help="Ignored (kept for train_model.py compatibility)")
    args = p.parse_args()
    main(**vars(args))
