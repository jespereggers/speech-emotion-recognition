import pandas as pd
import joblib
import numpy as np
import os
import sys

from scikit_routes.scripts.create_opensmile_features import wav_to_arff

project_path = os.path.abspath(__file__).split("/exec_randomforest_route.py")[0]


def prepare_input(feature_df, model_meta):
    cols = model_meta['feature_columns']
    X = pd.DataFrame(columns=cols)
    for c in cols:
        if c in feature_df.columns:
            X[c] = feature_df[c].astype(float)
        else:
            X[c] = 0.0
    if X.shape[0] > 1:
        X = X.mean(axis=0).to_frame().T
    return X

def main(wav_path, model_path):
    arff_file = wav_to_arff(wav_path)

    try:
        # 2) Load features from ARFF
        import io
        with open(arff_file, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        attr_lines = [l.strip() for l in lines if l.strip().lower().startswith("@attribute")]
        attrs = [l.split()[1].strip('"').strip("'") for l in attr_lines if len(l.split()) >= 2]

        # find @data
        data_idx = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("@data")), None)
        if data_idx is None:
            raise RuntimeError("No @data found in ARFF")
        data_lines = lines[data_idx + 1:]
        feat_df = pd.read_csv(io.StringIO(''.join(data_lines)), header=None, names=attrs)

        if feat_df.empty:
            raise RuntimeError("No features extracted from WAV")

        # Aggregate if multiple rows
        if len(feat_df) > 1:
            feat_df = feat_df.mean(axis=0).to_frame().T

        # 3) Load RF model
        meta = joblib.load(model_path)
        model = meta['model']
        label_encoder = meta['label_encoder']
        feature_columns = meta['feature_columns']

        # 4) Prepare input
        X = prepare_input(feat_df, meta)

        # 5) Predict
        probs = model.predict_proba(X)[0]
        classes = label_encoder.inverse_transform(np.arange(len(probs)))
        pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)

        print("Predicted probabilities:")
        for lbl, p in pairs:
            print(f"  {lbl}: {p:.4f}")
        print("Top:", pairs[0][0], "score:", pairs[0][1])

    finally:
        # Delete the temporary ARFF file
        if os.path.exists(arff_file):
            try:
                os.remove(arff_file)
            except Exception as e:
                print(f"Warning: failed to delete temp file {arff_file}: {e}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("wav_path", help="Path to .wav audio file")
    p.add_argument("--model", default=project_path+"/scikit_routes/models/rf_model.joblib")
    args = p.parse_args()
    main("/"+args.wav_path, args.model)
