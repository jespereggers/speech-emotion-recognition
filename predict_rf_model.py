import pandas as pd
import joblib
import numpy as np
import os

from config import LABELS
from opensmile.create_features import wav_to_arff

project_path = os.path.abspath(__file__).split("/predict_rf_model.py")[0]


def prepare_input(feature_df, model_meta):
    cols = model_meta['feature_columns']
    X = pd.DataFrame(columns=cols)
    for c in cols:
        X[c] = feature_df[c].astype(float) if c in feature_df.columns else 0.0
    if X.shape[0] > 1:
        X = X.mean(axis=0).to_frame().T
    return X


def main(wav_path, model_path):
    arff_file = wav_to_arff(wav_path)
    try:
        import io
        with open(arff_file, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        attr_lines = [l.strip() for l in lines if l.strip().lower().startswith("@attribute")]
        attrs = [l.split()[1].strip('"').strip("'") for l in attr_lines if len(l.split()) >= 2]

        data_idx = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("@data")), None)
        data_lines = lines[data_idx + 1:]
        feat_df = pd.read_csv(io.StringIO(''.join(data_lines)), header=None, names=attrs)

        if len(feat_df) > 1:
            feat_df = feat_df.mean(axis=0).to_frame().T

        meta = joblib.load(model_path)
        model = meta['model']
        label_encoder = meta['label_encoder']

        X = prepare_input(feat_df, meta)

        probs = model.predict_proba(X)[0]
        classes = label_encoder.inverse_transform(np.arange(len(probs)))

        prob_dict = {lbl: 0.0 for lbl in LABELS}
        for lbl, p in zip(classes, probs):
            if lbl in prob_dict:
                prob_dict[lbl] = float(p)

        print(prob_dict)

    finally:
        if os.path.exists(arff_file):
            try:
                os.remove(arff_file)
            except:
                pass


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("wav_path", help="Path to .wav audio file")
    p.add_argument("--model", default=project_path + "/models/rf_model.joblib")
    args = p.parse_args()
    main("/" + args.wav_path, args.model)
