import os
import subprocess
import csv

project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]


def normalize_wav(input_path: str, output_path: str = None) -> str:
    """
    Normalize a WAV file to 16 kHz mono with normalized volume.
    Uses ffmpeg loudnorm filter (approx. -23 LUFS, -1.5 dBTP).

    Args:
        input_path (str): Path to input WAV file.
        output_path (str): Optional output path. If None, stores under
            <same_dir>/normalized/<filename>.

    Returns:
        str: Absolute path to normalized WAV file.
    """
    if os.path.exists(os.path.abspath(output_path)):
        return os.path.abspath(output_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.basename(input_path)
        out_dir = os.path.join(base_dir, "normalized")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, base_name)

    # ffmpeg audio filters for normalization and cleanup
    afilter = (
        "loudnorm=I=-23:TP=-1.5:LRA=11:dual_mono=true,"
        "highpass=f=50,lowpass=f=8000,"
        "silenceremove=start_periods=1:start_duration=0.2:start_threshold=-50dB:"
        "stop_periods=1:stop_duration=0.2:stop_threshold=-50dB"
    )

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", input_path,
        "-ac", "1",             # mono
        "-ar", "16000",         # 16 kHz
        "-af", afilter,
        "-c:a", "pcm_s16le",    # 16-bit PCM
        output_path
    ]

    subprocess.run(cmd, check=True)
    return os.path.abspath(output_path)


def main():
    manifest = project_path + "/internal_data/manifest.csv"
    norm_dir = project_path + "/internal_data/normalized"
    os.makedirs(norm_dir, exist_ok=True)

    updated_rows = []

    # read + modify in memory
    with open(manifest, newline='', encoding='utf-8') as csvfile:
        reader = list(csv.reader(csvfile))
        header = reader[0]
        rows = reader[1:]
        total = len(rows)

        for i, row in enumerate(rows, start=1):
            if not row[0].startswith("/internal_data/normalized"):
                print(f"Normalizing {i}/{total}")
                normalize_wav(
                    project_path + row[0],
                    norm_dir + "/" + row[2]
                )
                row[0] = "/internal_data/normalized/" + row[2]
            updated_rows.append(row)

    # write back atomically
    tmp_path = manifest + ".tmp"
    with open(tmp_path, "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(updated_rows)
    os.replace(tmp_path, manifest)


if __name__ == "__main__":
    main()
