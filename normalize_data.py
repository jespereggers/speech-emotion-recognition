import os
import subprocess
import csv
import contextlib
import wave
import glob
from typing import List, Tuple

project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]

SEGMENT_MS = 655           # fixed segment length (ms)
TARGET_SR = 16000          # Hz, must match normalization
SAMPLES_PER_SEG = int(round(TARGET_SR * (SEGMENT_MS / 1000.0)))  # 10480 samples

def normalize_wav(input_path: str, output_path: str = None) -> str:
    """
    Normalize a WAV file to 16 kHz mono with normalized volume using ffmpeg (bundled via imageio-ffmpeg).
    Returns absolute path to the normalized WAV.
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
        output_path = os.path.join(out_dir, os.path.splitext(base_name)[0] + ".wav")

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
        "-ar", str(TARGET_SR),  # 16 kHz
        "-af", afilter,
        "-c:a", "pcm_s16le",    # 16-bit PCM
        output_path
    ]

    subprocess.run(cmd, check=True)
    return os.path.abspath(output_path)


def segment_wav_write_flat(
        in_wav: str,
        norm_dir: str,
        base_sample_id: str
) -> List[Tuple[str, str, str]]:
    """
    Split a normalized 16 kHz mono PCM16 WAV into fixed 655 ms chunks (10,480 samples each).
    Discards the remainder if it's shorter than one full segment.
    Writes segments DIRECTLY into `norm_dir` with filenames:
        <base_sample_id>_<N>.wav  (1-based counter)
    Returns list of tuples: (abs_path, new_id, filename).
    """
    os.makedirs(norm_dir, exist_ok=True)
    out_info = []

    with contextlib.closing(wave.open(in_wav, "rb")) as r:
        n_channels = r.getnchannels()
        sampwidth  = r.getsampwidth()
        framerate  = r.getframerate()
        n_frames   = r.getnframes()
        comptype, compname = r.getcomptype(), r.getcompname()

        # sanity checks (we produced mono 16k PCM16)
        if n_channels != 1 or framerate != TARGET_SR or sampwidth != 2 or comptype != "NONE":
            raise ValueError(f"Unexpected WAV format in {in_wav}: "
                             f"{n_channels}ch, {framerate}Hz, {8*sampwidth}bit, {comptype}")

        total_full_segments = n_frames // SAMPLES_PER_SEG

        for i in range(total_full_segments):
            start_frame = i * SAMPLES_PER_SEG
            r.setpos(start_frame)
            frames = r.readframes(SAMPLES_PER_SEG)

            seg_index_1based = i + 1
            new_id = f"{base_sample_id}_{seg_index_1based}"
            seg_filename = f"{new_id}.wav"
            seg_path = os.path.join(norm_dir, seg_filename)

            with contextlib.closing(wave.open(seg_path, "wb")) as w:
                w.setnchannels(1)
                w.setsampwidth(2)         # 16-bit
                w.setframerate(TARGET_SR) # 16 kHz
                w.writeframes(frames)

            out_info.append((os.path.abspath(seg_path), new_id, seg_filename))

    return out_info


def list_existing_segments(norm_dir: str, base_sample_id: str) -> List[Tuple[str, str, str]]:
    """
    Return existing segments (abs_path, id, filename) matching <base_sample_id>_*.wav in norm_dir.
    """
    pattern = os.path.join(norm_dir, f"{base_sample_id}_*.wav")
    paths = sorted(glob.glob(pattern))
    out = []
    for p in paths:
        fname = os.path.basename(p)
        if not fname.lower().endswith(".wav"):
            continue
        seg_id = os.path.splitext(fname)[0]  # equals base_sample_id_N
        out.append((os.path.abspath(p), seg_id, fname))
    return out


def write_manifest(manifest_path: str, rows: List[List[str]]) -> None:
    """
    Atomically write manifest.csv with fixed header: filepath,label,id,dataset,origin
    """
    header_out = ["filepath", "label", "id", "dataset", "origin"]
    tmp_path = manifest_path + ".tmp"
    with open(tmp_path, "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header_out)
        w.writerows(rows)
    os.replace(tmp_path, manifest_path)


def main():
    index_csv   = os.path.join(project_path, "internal_data/index.csv")
    manifest    = os.path.join(project_path, "internal_data/manifest.csv")
    norm_dir    = os.path.join(project_path, "internal_data/normalized")
    os.makedirs(norm_dir, exist_ok=True)

    segment_rows = []
    skipped_malformed = 0
    failed_normalize = 0
    failed_segment = 0

    with open(index_csv, newline='', encoding='utf-8') as csvfile:
        reader = list(csv.reader(csvfile))
        if not reader:
            print("[ERROR] Empty index.csv.")
            return

        header_in = reader[0]
        rows = reader[1:]

        # detect columns by name, with fallbacks
        def idx_of(*candidates, default=None):
            for c in candidates:
                if c in header_in:
                    return header_in.index(c)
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

            # base id used for new segments (kept exactly as provided; assumed safe)
            base_sample_id = orig_id if orig_id else os.path.splitext(filename)[0]

            # --- caching by existing segments ---
            existing = list_existing_segments(norm_dir, base_sample_id)
            if existing:
                # Reuse existing segments: no normalization or segmentation.
                if i % 50 == 0 or i == 1 or i == total:
                    print(f"[{i}/{total}] cache hit: {base_sample_id} -> {len(existing)} segments")
                for abs_path, seg_id, _fname in existing:
                    seg_rel = abs_path.replace(project_path, "")
                    if not seg_rel.startswith("/"):
                        seg_rel = "/" + seg_rel
                    segment_rows.append([
                        seg_rel.replace("\\", "/"),  # filepath
                        label,                       # label
                        seg_id,                      # id
                        dataset,                     # dataset
                        origin                       # origin
                    ])
                continue  # move to next index row

            # absolute input path
            abs_in = os.path.join(project_path, rel_path.lstrip("/"))

            # If already normalized, segment that; else normalize to temp in normalized/
            is_already_norm = rel_path.startswith("/internal_data/normalized/")

            temp_full_norm = os.path.join(norm_dir, f"__tmp_fullnorm__{base_sample_id}.wav")

            if i % 50 == 0 or i == 1 or i == total:
                print(f"[{i}/{total}] processing: {rel_path}")

            try:
                if is_already_norm:
                    norm_input = abs_in
                else:
                    norm_input = normalize_wav(abs_in, temp_full_norm)
            except Exception as e:
                failed_normalize += 1
                print(f"[WARN] Normalize failed for row {i}: {abs_in} -> {temp_full_norm} :: {e}")
                continue

            # Segment directly into normalized/
            try:
                seg_info = segment_wav_write_flat(norm_input, norm_dir, base_sample_id)
            except Exception as e:
                failed_segment += 1
                print(f"[WARN] Segmentation failed for row {i}: {norm_input} :: {e}")
                if not is_already_norm and os.path.exists(norm_input):
                    try: os.remove(norm_input)
                    except Exception: pass
                continue

            for abs_path, new_id, _new_fname in seg_info:
                seg_rel = abs_path.replace(project_path, "")
                if not seg_rel.startswith("/"):
                    seg_rel = "/" + seg_rel
                segment_rows.append([
                    seg_rel.replace("\\", "/"),  # filepath
                    label,                       # label
                    new_id,                      # id
                    dataset,                     # dataset
                    origin                       # origin
                ])

            # cleanup temp normalized full-length file if we created it
            if not is_already_norm and os.path.exists(norm_input):
                try:
                    os.remove(norm_input)
                except Exception:
                    pass

    if not segment_rows:
        print("[ERROR] No segments produced. manifest.csv not created.")
        return

    # Write fresh manifest.csv with the fixed header
    write_manifest(manifest, segment_rows)
    print(
        "Done.\n"
        f"manifest.csv created with {len(segment_rows)} segment rows\n"
        f"Skipped malformed: {skipped_malformed} | "
        f"Failed normalize: {failed_normalize} | "
        f"Failed segment: {failed_segment}"
    )


if __name__ == "__main__":
    main()
