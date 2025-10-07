import os
import subprocess
import getpass


def wav_to_arff(wav_path, output_dir=None, smile_bin=None, config_file=None):
    """
    Convert a single WAV file to an ARFF using OpenSMILE.
    """
    # Defaults
    project_path = os.path.abspath(__file__).split("/sklearn-routes")[0]
    wav_path = project_path + wav_path
    if output_dir is None:
        output_dir = os.path.join(project_path, "sklearn-routes", "data", "features")
    if smile_bin is None:
        smile_bin = f"/home/{getpass.getuser()}/opensmile/build/progsrc/smilextract/SMILExtract"
    if config_file is None:
        config_file = f"/home/{getpass.getuser()}/opensmile/config/emobase/emobase.conf"

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    out_file = os.path.join(output_dir, f"{base}.arff")

    cmd = [smile_bin, "-C", config_file, "-I", wav_path, "-O", out_file]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"OpenSMILE failed for {wav_path}: {e}")

    return out_file


if __name__ == "__main__":
    import pandas as pd

    # CSV with WAV paths
    project_path = os.path.abspath(__file__).split("sklearn-routes/")[0]
    csv_file = os.path.join(project_path, "sklearn-routes", "data", "labels.csv")
    df = pd.read_csv(csv_file)

    for idx, row in df.iterrows():
        wav_path = os.path.join(project_path, row['filepath'])
        print(f"Processing {wav_path} ...")
        arff_file = wav_to_arff(wav_path)
        print(f" -> Saved to {arff_file}")
