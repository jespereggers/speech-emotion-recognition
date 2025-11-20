import os
import subprocess
import csv
import glob
from typing import List, Tuple

project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]

TARGET_SR = 16000          # Hz, must match normalization
MAX_DURATION = 15          # Maximum duration in seconds

def normalize_wav(input_path: str, output_path: str, max_duration: int) -> str:
    """
    Normalize a WAV file to 16 kHz mono with normalized volume (and trim to max_duration) using ffmpeg.
    Returns absolute path to the normalized WAV.
    """
    if os.path.exists(os.path.abspath(output_path)):
        return os.path.abspath(output_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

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
        "-t", str(max_duration), # Trim to maximum duration (e.g., 15s)
        "-ac", "1",             # mono
        "-ar", str(TARGET_SR),  # 16 kHz
        "-af", afilter,
        "-c:a", "pcm_s16le",    # 16-bit PCM
        output_path
    ]

    subprocess.run(cmd, check=True)
    return os.path.abspath(output_path)

def list_existing_normalized_files(norm_dir: str, base_sample_id: str) -> List[Tuple[str, str]]:
    """
    Return existing normalized file (abs_path, id) matching <base_sample_id>.wav in norm_dir.
    """
    pattern = os.path.join(norm_dir, f"{base_sample_id}.wav")
    paths = glob.glob(pattern)
    out = []
    if paths:
        p = paths[0]
        fname = os.path.basename(p)
        if fname.lower().endswith(".wav"):
            file_id = os.path.splitext(fname)[0]  # equals base_sample_id
            out.append((os.path.abspath(p), file_id))
    return out


def main():
    index_csv   = os.path.join(project_path, "internal_data/index.csv")
    norm_dir    = os.path.join(project_path, "internal_data/normalized")
    os.makedirs(norm_dir, exist_ok=True)

    normalized_rows = [] # Renamed from segment_rows
    skipped_malformed = 0
    failed_normalize = 0

    with open(index_csv, newline='', encoding='utf-8') as csvfile:
        reader = list(csv.reader(csvfile))
        if not reader:
            print("[ERROR] Empty index.csv.")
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
        idx_id       = idx_of("id", default=None)
        idx_dataset  = idx_of("dataset", default=None)
        idx_origin   = idx_of("origin", default=None)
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

            label   = (row[idx_label].strip() if idx_label is not None and idx_label < len(row) else "")
            orig_id = (row[idx_id].strip() if idx_id is not None and idx_id < len(row) else "")
            dataset = (row[idx_dataset].strip() if idx_dataset is not None and idx_dataset < len(row) else "")
            origin  = (row[idx_origin].strip() if idx_origin is not None and idx_origin < len(row) else rel_path)

            # derive filename if no explicit column
            if idx_fname is not None and idx_fname < len(row) and row[idx_fname].strip():
                filename = row[idx_fname].strip()
            else:
                filename = os.path.basename(rel_path)

            # base id used for new file (kept exactly as provided; assumed safe)
            base_sample_id = orig_id if orig_id else os.path.splitext(filename)[0]

            # Define the final output path for the normalized file
            norm_output_path = os.path.join(norm_dir, f"{base_sample_id}.wav")

            # --- caching by existing normalized file ---
            existing = list_existing_normalized_files(norm_dir, base_sample_id)
            if existing:
                # Reuse existing file: no normalization.
                abs_path, file_id = existing[0]
                if i % 50 == 0 or i == 1 or i == total:
                    print(f"[{i}/{total}] cache hit: {base_sample_id} -> 1 file")

                file_rel = abs_path.replace(project_path, "")
                if not file_rel.startswith("/"):
                    file_rel = "/" + file_rel
                normalized_rows.append([
                    file_rel.replace("\\", "/"),  # filepath
                    label,                       # label
                    file_id,                     # id
                    dataset,                     # dataset
                    origin                       # origin
                ])
                continue  # move to next index row

            # absolute input path
            abs = os.path.join(project_path, rel_path.lstrip("/"))

            if i % 50 == 0 or i == 1 or i == total:
                print(f"[{i}/{total}] processing: {rel_path}")

            try:
                # Normalization is performed directly to the final path (norm_output_path)
                abs_path = normalize_wav(abs, norm_output_path, MAX_DURATION)
            except Exception as e:
                failed_normalize += 1
                print(f"[WARN] Normalize failed for row {i}: {abs} -> {norm_output_path} :: {e}")
                continue

            # Record the successfully normalized file
            file_rel = abs_path.replace(project_path, "")
            if not file_rel.startswith("/"):
                file_rel = "/" + file_rel
            normalized_rows.append([
                file_rel.replace("\\", "/"),  # filepath
                label,                       # label
                base_sample_id,              # id (no segmentation suffix)
                dataset,                     # dataset
                origin                       # origin
            ])


    if not normalized_rows:
        print("[ERROR] No normalized files produced. manifest.csv not created.")
        return

    print(
        "Done.\n"
        f"Normalized files produced: {len(normalized_rows)}\n"
        f"Skipped malformed: {skipped_malformed} | "
        f"Failed normalize: {failed_normalize}"
    )


if __name__ == "__main__":
    main()