import os
import subprocess
import csv

project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]

def normalize_wav(input_path: str, output_path: str = None) -> str:
    """
    Normalize a WAV file to 16 kHz mono with normalized volume using ffmpeg (bundled via imageio-ffmpeg).
    """
    if output_path is not None and os.path.exists(os.path.abspath(output_path)):
        return os.path.abspath(output_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    if output_path is None:
        base_dir = os.path.dirname(input_path)
        base_name = os.path.basename(input_path)
        out_dir = os.path.join(base_dir, "normalized")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, base_name)

    afilter = (
        "loudnorm=I=-23:TP=-1.5:LRA=11:dual_mono=true,"
        "highpass=f=50,lowpass=f=8000,"
        "silenceremove=start_periods=1:start_duration=0.2:start_threshold=-50dB:"
        "stop_periods=1:stop_duration=0.2:stop_threshold=-50dB"
    )

    import imageio_ffmpeg
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y",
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
    manifest = os.path.join(project_path, "internal_data/manifest.csv")
    norm_dir = os.path.join(project_path, "internal_data/normalized")
    os.makedirs(norm_dir, exist_ok=True)

    updated_rows = []
    skipped_malformed = 0
    failed_normalize = 0

    # read all rows
    with open(manifest, newline='', encoding='utf-8') as csvfile:
        reader = list(csv.reader(csvfile))
        if not reader:
            print("[ERROR] Empty manifest.")
            return

        header = reader[0]
        rows = reader[1:]

        # detect columns by name, with fallbacks
        def idx_of(*candidates, default=None):
            for c in candidates:
                if c in header:
                    return header.index(c)
            return default

        idx_filepath = idx_of("filepath", "path", default=0)
        idx_label    = idx_of("label", "emotion", default=None)
        idx_fname    = idx_of("filename", "basename", "fname", default=None)

        total = len(rows)
        for i, row in enumerate(rows, start=1):
            # skip empty / malformed
            if not row or len(row) <= idx_filepath:
                skipped_malformed += 1
                continue

            rel_path = row[idx_filepath].strip()
            if not rel_path:
                skipped_malformed += 1
                continue

            # derive filename if no explicit column
            if idx_fname is not None and idx_fname < len(row) and row[idx_fname].strip():
                filename = row[idx_fname].strip()
            else:
                # derive from filepath
                filename = os.path.basename(rel_path)

            # ensure .wav extension for output name
            root, ext = os.path.splitext(filename)
            if ext.lower() not in [".wav", ".flac", ".mp3", ".m4a", ".ogg"]:
                # if weird, still use root + .wav
                filename = root + ".wav"
            else:
                # normalize to .wav for target
                filename = root + ".wav"

            # absolute input path
            abs_in = os.path.join(project_path, rel_path.lstrip("/"))
            # target normalized relative + absolute
            rel_out = f"/internal_data/normalized/{filename}"
            abs_out = os.path.join(project_path, rel_out.lstrip("/"))

            # already normalized? (row points to normalized)
            if rel_path.startswith("/internal_data/normalized"):
                updated_rows.append(row)
                if i % 50 == 0 or i == total:
                    print(f"Skipping (already normalized) {i}/{total}")
                continue

            # ensure parent dir
            os.makedirs(os.path.dirname(abs_out), exist_ok=True)

            # progress
            if i % 50 == 0 or i == 1 or i == total:
                print(f"Normalizing {i}/{total}")

            try:
                normalize_wav(abs_in, abs_out)
                # rewrite path to normalized
                row[idx_filepath] = rel_out
                # if filename column exists, update it too
                if idx_fname is not None:
                    # pad row if shorter
                    if idx_fname >= len(row):
                        row.extend([""] * (idx_fname - len(row) + 1))
                    row[idx_fname] = filename
            except Exception as e:
                failed_normalize += 1
                print(f"[WARN] Normalize failed for row {i}: {abs_in} -> {abs_out} :: {e}")

            updated_rows.append(row)

    # write back atomically
    tmp_path = manifest + ".tmp"
    with open(tmp_path, "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(updated_rows)
    os.replace(tmp_path, manifest)

    print(f"Done. Updated rows: {len(updated_rows)} / skipped malformed: {skipped_malformed} / failed normalize: {failed_normalize}")

if __name__ == "__main__":
    main()
