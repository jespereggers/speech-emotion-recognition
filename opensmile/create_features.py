"""
Legacy openSMILE feature extraction path.

The current supported route is the top-level create_smile_features.py script,
which writes cached features into internal_data/embeddings/.
"""

import os
import subprocess
import getpass

import sys
sys.path.append(".")
from config import OPENSMILE_BIN_PATH, OPENSMILE_CONF_PATH

project_path = __file__.rsplit("/",2)[0]


import os, subprocess, tempfile, shutil

def wav_to_arff(wav_path, output_dir=None, smile_bin=None, config_file=None):
    wav_path = project_path + wav_path  # your original line

    # ---------- NEW: create safe filename ----------
    dirname = os.path.dirname(wav_path)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    parts = base.split("-")
    if len(parts) > 6:
        safe_base = "-".join(parts[:6])  # trim to expected format
    else:
        safe_base = base

    tmp_wav = os.path.join(dirname, safe_base + ".wav")
    if tmp_wav != wav_path:
        shutil.copy2(wav_path, tmp_wav)   # safe copy, original untouched
    # ----------------------------------------------

    # defaults (your original code)
    if output_dir is None:
        output_dir = project_path + "/internal_data/opensmile/features"
    if smile_bin is None:
        smile_bin = OPENSMILE_BIN_PATH
    if config_file is None:
        config_file = OPENSMILE_CONF_PATH

    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, safe_base + ".arff")

    cmd = [smile_bin, "-C", config_file, "-I", tmp_wav, "-O", out_file]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"OpenSMILE failed for {wav_path}: {e}")
    finally:
        if tmp_wav != wav_path:
            os.remove(tmp_wav)  # cleanup temp copy

    return out_file



if __name__ == "__main__":
    import pandas as pd

    # CSV with WAV paths
    csv_file = project_path + "/internal_data/manifest.csv"
    df = pd.read_csv(csv_file)

    for idx, row in df.iterrows():
        wav_path = os.path.join(project_path, row['filepath'])
        print(f"Processing {wav_path} ...")
        arff_file = wav_to_arff(wav_path)
        print(f" -> Saved to {arff_file}")
