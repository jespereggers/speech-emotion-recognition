# /home/jesper/vocal-emo-classifiers/torch_pipelines/common/data_utils.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = os.path.abspath(__file__).split("/torch_pipelines")[0]

def resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p if os.path.exists(p) else os.path.join(PROJECT_ROOT, p.lstrip("/"))
    return os.path.join(PROJECT_ROOT, p)

def load_labels_df(csv_path: str):
    df = pd.read_csv(csv_path)
    if "filepath" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filepath"})
    df["filepath"] = df["filepath"].apply(resolve_path)
    return df

def stratified_splits(df: pd.DataFrame, seed=42):
    le = LabelEncoder()
    work = df.copy()
    work["label_enc"] = le.fit_transform(work["label"])
    train_df, test_df = train_test_split(work, test_size=0.2, random_state=seed, stratify=work["label_enc"])
    train_df, val_df  = train_test_split(train_df, test_size=0.15, random_state=seed, stratify=train_df["label_enc"])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True), le
