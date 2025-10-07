import pandas as pd
import os
import io


def parse_arff_like(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    attr_lines = [l.strip() for l in lines if l.strip().lower().startswith("@attribute")]
    attrs = []
    for l in attr_lines:
        parts = l.split()
        if len(parts) >= 2:
            name = parts[1].strip().strip('"').strip("'")
            attrs.append(name)
    data_idx = None
    for i, l in enumerate(lines):
        if l.strip().lower().startswith("@data"):
            data_idx = i
            break
    if data_idx is None:
        content = ''.join(lines)
        return pd.read_csv(io.StringIO(content))
    data_lines = lines[data_idx + 1:]
    csv_text = ''.join(data_lines).strip()
    df = pd.read_csv(io.StringIO(csv_text), header=None, names=attrs)
    return df

def path_to_stem(path_string):
    """
    Nimmt einen Pfad-String (relativ oder absolut) oder nur einen Namen
    und gibt den Dateistamm (basename ohne extension) zurück.
    """
    s = str(path_string).strip().strip('"').strip("'")
    base = os.path.basename(s)
    stem = os.path.splitext(base)[0]
    return stem

def combine_features(features_dir, labels_csv, out_csv):
    # read labels CSV first (so we can compute expected stems quickly)
    print(features_dir, labels_csv, out_csv)
    labels_df = pd.read_csv(labels_csv)
    if 'label' not in labels_df.columns:
        raise ValueError("labels.csv muss eine Spalte 'label' enthalten.")
    # Accept either 'filename' column or any column with path strings named 'file'/'path'
    if 'filename' not in labels_df.columns:
        # create a 'filename' column from the first column if needed
        first_col = labels_df.columns[0]
        labels_df = labels_df.rename(columns={first_col: 'filename'})
    # compute stems from the label paths
    labels_df['stem'] = labels_df['filename'].apply(path_to_stem)

    # build a dict from stem -> label for fast lookup
    stem_to_label = dict(zip(labels_df['stem'].astype(str), labels_df['label'].astype(str)))

    rows = []
    files = sorted([f for f in os.listdir(features_dir) if f.lower().endswith(('.arff', '.csv'))])
    print("FILES: ", files)
    for fn in files:
        path = os.path.join(features_dir, fn)
        try:
            df = parse_arff_like(path)
        except Exception as e:
            print("Error parsing", path, e)
            continue
        if len(df) > 1:
            df = df.mean(axis=0).to_frame().T
        row = df.iloc[0].to_dict() if len(df) >= 1 else {}
        feature_stem = os.path.splitext(fn)[0]
        row['filename'] = feature_stem

        # find label from labels_df via stem
        label = stem_to_label.get(feature_stem)
        if label is None:
            print(f"Warning: No label found for feature file '{fn}' (stem='{feature_stem}'). Skipping.")
            continue
        row['label'] = label
        rows.append(row)

    if len(rows) == 0:
        raise RuntimeError("Keine Feature-Dateien mit zugeordneten Labels gefunden. Prüfe data/features und data/labels.csv.")

    features_df = pd.DataFrame(rows)

    cols = [c for c in features_df.columns if c not in ['filename','label']]
    ordered_cols = ['filename'] + cols + ['label']
    features_df = features_df[ordered_cols]

    # save
    features_df.to_csv(out_csv, index=False)
    print("Wrote", out_csv, "with shape", features_df.shape)
    return features_df

if __name__ == "__main__":
    import argparse

    project_path = os.path.abspath(__file__).split("sklearn-routes/")[0]
    p = argparse.ArgumentParser()
    print(project_path+"/sklearn-routes/data/features")
    p.add_argument("--features_dir", default=project_path+"/sklearn-routes/data/features")
    p.add_argument("--labels_csv", default=project_path+"/sklearn-routes/data/labels.csv")
    p.add_argument("--out_csv", default=project_path+"/sklearn-routes/data/combined_features.csv")
    args = p.parse_args()
    combine_features(args.features_dir, args.labels_csv, args.out_csv)
