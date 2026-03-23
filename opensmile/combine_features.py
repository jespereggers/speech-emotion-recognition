"""
Legacy openSMILE feature aggregation helper.

This file is retained for historical compatibility. The current openSMILE path
uses create_smile_features.py and the smile_* model routes directly.
"""

import pandas as pd
import os
import io
import time

NA_TOKENS = ["?", "??", "unknown", "UNK", "NaN", "nan", "NULL", "null", "None"]

def parse_arff_like(path):
    """Parse a (OpenSMILE-like) ARFF/CSV. Returns a raw DataFrame (may contain strings)."""
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    # collect attribute names if present
    attr_lines = [l.strip() for l in lines if l.strip().lower().startswith("@attribute")]
    attrs = []
    for l in attr_lines:
        parts = l.split()
        if len(parts) >= 2:
            name = parts[1].strip().strip('"').strip("'")
            attrs.append(name)

    # find @data marker if ARFF-like
    data_idx = None
    for i, l in enumerate(lines):
        if l.strip().lower().startswith("@data"):
            data_idx = i
            break

    if data_idx is None:
        # fallback: treat full file as CSV
        content = ''.join(lines)
        return pd.read_csv(io.StringIO(content), na_values=NA_TOKENS)

    # read lines after @data as CSV, use attrs if available
    data_lines = lines[data_idx + 1:]
    csv_text = ''.join(data_lines).strip()
    if attrs:
        df = pd.read_csv(io.StringIO(csv_text), header=None, names=attrs, na_values=NA_TOKENS)
    else:
        df = pd.read_csv(io.StringIO(csv_text), na_values=NA_TOKENS)
    return df

def to_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert all columns except 'name' to numeric; coerce errors to NaN.
    Return only columns that end up numeric (drop all-NaN columns).
    """
    if df is None or df.empty:
        return pd.DataFrame()

    num_cols = {}
    for c in df.columns:
        if c.lower() == "name":
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        num_cols[c] = s

    num_df = pd.DataFrame(num_cols)
    num_df = num_df.dropna(how="all", axis=1)
    return num_df

def path_to_stem(path_string):
    """Return basename without extension from a path-like string."""
    s = str(path_string).strip().strip('"').strip("'")
    base = os.path.basename(s)
    stem = os.path.splitext(base)[0]
    return stem

def combine_features(features_dir, labels_csv, out_csv, refresh_if_newer=True):
    # read labels first
    print(features_dir, labels_csv, out_csv)
    labels_df = pd.read_csv(labels_csv)
    if 'label' not in labels_df.columns:
        raise ValueError("labels.csv muss eine Spalte 'label' enthalten.")

    # Ensure we have a 'filename' column that contains path-like entries
    if 'filename' not in labels_df.columns:
        first_col = labels_df.columns[0]
        labels_df = labels_df.rename(columns={first_col: 'filename'})

    labels_df['stem'] = labels_df['filename'].apply(path_to_stem)
    stem_to_label = dict(zip(labels_df['stem'].astype(str), labels_df['label'].astype(str)))

    # Load cache if exists
    cached = None
    if os.path.exists(out_csv):
        try:
            cached = pd.read_csv(out_csv)
            # ensure expected cols
            if 'filename' not in cached.columns or 'label' not in cached.columns:
                cached = None
        except Exception:
            cached = None

    cached_stems = set()
    cached_by_stem = {}
    if cached is not None and not cached.empty:
        # normalize to string
        cached['filename'] = cached['filename'].astype(str)
        cached_stems = set(cached['filename'].tolist())
        # map stem->row dict (for fast updates)
        cached_by_stem = {row['filename']: row for _, row in cached.iterrows()}

    rows_out = []
    files = sorted([f for f in os.listdir(features_dir) if f.lower().endswith(('.arff', '.csv'))])
    print(f"FILES: {len(files)}")

    skipped_cached = 0
    skipped_no_label = 0
    skipped_no_numeric = 0
    updated_due_to_label = 0
    rebuilt_due_to_mtime = 0
    new_rows = 0

    for fn in files:
        path = os.path.join(features_dir, fn)
        stem = os.path.splitext(fn)[0]
        label = stem_to_label.get(stem)

        # if no label, skip
        if label is None:
            skipped_no_label += 1
            # keep cached row if it exists (but label may be stale); better to skip entirely
            continue

        # check cache hit
        cached_row = cached_by_stem.get(stem)
        feature_mtime = None
        try:
            feature_mtime = os.path.getmtime(path)
        except OSError:
            feature_mtime = None

        def build_row_from_file():
            # parse + numeric
            raw_df = parse_arff_like(path)
            feat_df = to_numeric_features(raw_df)
            if feat_df.empty or feat_df.shape[1] == 0:
                return None
            if len(feat_df) > 1:
                row_series = feat_df.mean(axis=0)
            else:
                row_series = feat_df.iloc[0]
            row = row_series.to_dict()
            row['filename'] = stem
            print(row['filename'])
            row['label'] = label
            if feature_mtime is not None:
                row['source_mtime'] = feature_mtime
            return row

        if cached_row is not None:
            # if label changed, update label in cached row
            row_label = str(cached_row.get('label', ''))
            cached_mtime = cached_row.get('source_mtime', None)

            # rebuild if refresh_if_newer and feature changed
            needs_rebuild = False
            if refresh_if_newer and feature_mtime is not None and cached_mtime is not None:
                try:
                    needs_rebuild = float(feature_mtime) > float(cached_mtime)
                except Exception:
                    needs_rebuild = True

            if needs_rebuild:
                new_row = build_row_from_file()
                if new_row is None:
                    skipped_no_numeric += 1
                    continue
                rebuilt_due_to_mtime += 1
                rows_out.append(new_row)
            else:
                # reuse cached row, but ensure label stays in sync
                if row_label != label:
                    cached_row = dict(cached_row)
                    cached_row['label'] = label
                    updated_due_to_label += 1
                # keep source_mtime if missing
                if feature_mtime is not None and pd.isna(cached_row.get('source_mtime', None)):
                    cached_row = dict(cached_row)
                    cached_row['source_mtime'] = feature_mtime
                rows_out.append(dict(cached_row))
                skipped_cached += 1
        else:
            # new file
            new_row = build_row_from_file()
            if new_row is None:
                skipped_no_numeric += 1
                continue
            new_rows += 1
            rows_out.append(new_row)

    if len(rows_out) == 0:
        raise RuntimeError(
            "Keine Feature-Dateien mit zugeordneten Labels gefunden.\n"
            f"- Examined files: {len(files)}\n"
            f"- Skipped (cached): {skipped_cached}\n"
            f"- Skipped (no numeric): {skipped_no_numeric}\n"
            f"- Skipped (no label):  {skipped_no_label}\n"
        )

    features_df = pd.DataFrame(rows_out)

    # reorder columns — include source_mtime if present
    cols = [c for c in features_df.columns if c not in ['filename','label']]
    ordered_cols = ['filename'] + cols + ['label']
    features_df = features_df[ordered_cols]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    tmp_path = out_csv + ".tmp"
    features_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_csv)

    print(
        f"Wrote {out_csv} with shape {features_df.shape} | "
        f"cached_used={skipped_cached}, rebuilt_newer={rebuilt_due_to_mtime}, "
        f"new_rows={new_rows}, label_updates={updated_due_to_label}, "
        f"skipped_no_numeric={skipped_no_numeric}, skipped_no_label={skipped_no_label}"
    )
    return features_df

if __name__ == "__main__":
    import argparse
    project_path = os.path.abspath(__file__).split("opensmile/")[0]
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", default=project_path + "/internal_data/opensmile/features")
    p.add_argument("--labels_csv",  default=project_path + "/internal_data/manifest.csv")
    p.add_argument("--out_csv",     default=project_path + "/internal_data/opensmile/features.csv")
    p.add_argument("--no_refresh_if_newer", action="store_true",
                   help="If set, do not rebuild rows when feature file mtime is newer than cached.")
    args = p.parse_args()
    combine_features(
        args.features_dir,
        args.labels_csv,
        args.out_csv,
        refresh_if_newer=not args.no_refresh_if_newer
    )
