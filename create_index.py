import os
import csv
import json
import re
import glob
import sys
import subprocess
from pathlib import Path
from typing import List, Tuple

from config import INDEX_DEFAULT_CONFIG
from tools.main import sha256_base62


RAVDESS_LABELS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

CREMA_D_LABELS = {
    "SAD": "sad",
    "NEU": "neutral",
    "HAP": "happy",
    "FEA": "fearful",
    "DIS": "disgust",
    "ANG": "angry",
}

TESS_LABELS = {
    "sad": "sad",
    "ps": "unknown",
    "neutral": "neutral",
    "fear": "fearful",
    "disgust": "disgust",
    "angry": "angry",
    "happy": "happy"
}

IEMOCAP_LABELS = {
    "ang": "angry",
    "hap": "happy",
    "exc": "happy",
    "sad": "sad",
    "fru": "frustrated",
    "fea": "fearful",
    "sur": "surprised",
    "neu": "neutral",
    "dis": "disgust",
    "xxx": "unknown"
}

EMODB_LABELS = {
    "happiness": "happy",
    "neutral": "neutral",
    "anger": "angry",
    "sadness": "sad",
    "fear": "fearful",
    "boredom": "bored",
    "disgust": "disgust"
}

CUSTOM_LABELS = {
    "01": "angry",
    "02": "disgust",
    "03": "happy",
    "04": "sad",
    "05": "neutral",
    "06": "fearful",
}


project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]
PROJECT_ROOT = Path(project_path)

TARGET_SR = 16000          # Hz, must match normalization
MAX_DURATION = 15          # Maximum duration in seconds
ACTIVE_LABELS = set()
ACTIVE_SOURCES = set()


def norm_dataset_name(dataset: str) -> str:
    return (dataset or "").lower().replace("-", "_")


def load_index_config():
    if len(sys.argv) > 1:
        cfg_path = Path(sys.argv[1])
        print(f"[INFO] Using index config file: {cfg_path}")
    else:
        cfg_path = Path(INDEX_DEFAULT_CONFIG)
        print(f"[INFO] No index config specified -> using default: {cfg_path}")

    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    if not cfg_path.exists():
        raise FileNotFoundError(f"Index config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    labels = set(cfg.get("LABELS", []))
    sources = set(norm_dataset_name(s) for s in cfg.get("SOURCES", []))
    return labels, sources

# ---------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------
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


def get_from_custom():
    if not os.path.isdir(project_path + "/training/custom"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/custom"):
        for file in files:
            if ".wav" in file and "Identifier" not in file:
                file_name = os.path.splitext(file)[0]
                file_label = CUSTOM_LABELS[file_name.split("-")[0]]
                if not ACTIVE_LABELS or file_label in ACTIVE_LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(file_path), "custom", file_path))

    return matching_files


def get_from_ravdess():
    if not os.path.isdir(project_path + "/training/RAVDESS"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/RAVDESS"):
        for file in files:
            if file.startswith("03-01") and "Identifier" not in file:
                file_name = os.path.splitext(file)[0]
                file_label = RAVDESS_LABELS[file_name.split("-")[2]]
                if not ACTIVE_LABELS or file_label in ACTIVE_LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(file_path), "RAVDESS", file_path))

    return matching_files


def get_from_crema_d():
    if not os.path.isdir(project_path + "/training/CREMA-D/AudioWAV"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/CREMA-D/AudioWAV"):
        for file in files:
            if file.endswith(".wav") and "Identifier" not in file:
                file_name = os.path.splitext(file)[0]
                file_label = CREMA_D_LABELS[file_name.split("_")[2]]
                if not ACTIVE_LABELS or file_label in ACTIVE_LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(file_path), "CREMA-D", file_path))

    return matching_files


def get_from_tess():
    if not os.path.isdir(project_path + "/training/TESS"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/TESS"):
        for file in files:
            if file.endswith(".wav") and "Identifier" not in file:
                file_name = os.path.splitext(file)[0]
                file_label = TESS_LABELS[file_name.split("_")[2]]
                if not ACTIVE_LABELS or file_label in ACTIVE_LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(file_path), "TESS", file_path))

    return matching_files


def get_from_iemocap():
    database_path = project_path + "/training/IEMOCAP"

    if not os.path.isdir(database_path):
        return []

    matching_files = []

    for folder in os.listdir(database_path):
        session_path = os.path.join(database_path, folder)

        if "Session" in folder:
            # Iterate trough all sessions

            for dialog in os.listdir(session_path + "/sentences/wav/"):
                # Iterate trough all dialogues in session
                dialog_path = os.path.join(session_path + "/sentences/wav/", dialog)

                for root, dirs, files in os.walk(dialog_path):
                    for file in files:
                        if file.endswith(".wav") and "Identifier" not in file:
                            sentence_path = os.path.join(dialog_path, file)
                            emotion = get_iemocap_emotion_from_wav(sentence_path)
                            if emotion in IEMOCAP_LABELS:
                                file_label = IEMOCAP_LABELS[emotion]
                                if not ACTIVE_LABELS or file_label in ACTIVE_LABELS:
                                    file_path = sentence_path.replace(project_path, "")
                                    matching_files.append((file_path, file_label, get_id(file_path), "IEMOCAP", file_path))
                                    
    return matching_files


def get_from_emodb():
    # Support both "EmoDB" and "emodb" folder names
    emodb_root = os.path.join(project_path, "training", "EmoDB")
    if not os.path.isdir(emodb_root):
        emodb_root = os.path.join(project_path, "training", "emodb")
    if not os.path.isdir(emodb_root):
        return []

    csv_path = os.path.join(emodb_root, "db.emotion.csv")
    if not os.path.isfile(csv_path):
        return []

    matching_files = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_file = row.get("file", "").strip()
            emotion = row.get("emotion", "").strip().lower()
            if not rel_file or not emotion:
                continue

            if emotion not in EMODB_LABELS:
                continue

            file_label = EMODB_LABELS[emotion]
            if ACTIVE_LABELS and file_label not in ACTIVE_LABELS:
                continue

            abs_path = os.path.join(emodb_root, rel_file)
            rel_path = abs_path.replace(project_path, "")
            if not rel_path.startswith("/"):
                rel_path = "/" + rel_path

            matching_files.append(
                (rel_path, file_label, get_id(rel_path), "EMODB", rel_path)
            )

    return matching_files




def get_iemocap_emotion_from_wav(wav_path):
    """
    Given a full path to an IEMOCAP utterance .wav file,
    return the annotated emotion (e.g., 'ang', 'neu', 'fru', 'exc', 'sad', etc.).
    """

    # Extract info
    wav_path = os.path.abspath(wav_path)
    parts = wav_path.split(os.sep)

    # e.g. Session5/sentences/wav/Ses05F_impro01/Ses05F_impro01_M009.wav
    session_folder = [p for p in parts if p.lower().startswith("session")][0]
    session_path = os.path.join("/", *parts[:parts.index(session_folder)+1])
    dialog_id = parts[-2]                # e.g. "Ses05F_impro01"
    utt_id = os.path.splitext(parts[-1])[0]  # e.g. "Ses05F_impro01_M009"

    # Locate annotation file
    emo_file = os.path.join(session_path, "dialog", "EmoEvaluation", f"{dialog_id}.txt")
    if not os.path.isfile(emo_file):
        raise FileNotFoundError(f"Annotation file not found: {emo_file}")

    # Parse annotation file
    inline_re = re.compile(
        r"^\s*\[.*?\]\s+(?P<utt>\S+)\s+(?P<emo>[A-Za-z]+)\s+\[", re.UNICODE
    )

    with open(emo_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = inline_re.match(line)
            if m and m.group("utt") == utt_id:
                return m.group("emo").lower()

    raise ValueError(f"Emotion not found for utterance ID: {utt_id}")


def get_iemocap_emotion(wav_filename, iemocap_root):
    """
    Given a .wav filename like 'Ses05F_script02_1_F000.wav' and the root path of the IEMOCAP dataset,
    return the emotion label as annotated in IEMOCAP (e.g. 'ang', 'exc', 'neu', 'sad').

    Example:
        get_iemocap_emotion("Ses05F_script02_1_F000.wav", "/path/to/IEMOCAP_fullWithoutVideo")
        -> "ang"
    """
    # remove path and extension
    utt_id = os.path.splitext(os.path.basename(wav_filename))[0]   # Ses05F_script02_1_F000
    dialog_id = "_".join(utt_id.split("_")[:-1])                   # Ses05F_script02_1
    session_id = f"Session{utt_id[3:5]}"                           # Ses05F_script02_1_F000 → Session05

    # locate emotion annotation file
    emo_file = os.path.join(iemocap_root, session_id, "dialog", "EmoEvaluation", f"{dialog_id}.txt")
    if not os.path.isfile(emo_file):
        raise FileNotFoundError(f"Annotation file not found: {emo_file}")

    # parse annotation file
    with open(emo_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        if line.strip() == f"[{utt_id}]":
            # emotion label is usually on the next non-empty line
            for j in range(i + 1, len(lines)):
                label_line = lines[j].strip()
                if label_line and not label_line.startswith("[") and not label_line.startswith("("):
                    return label_line.split()[0]
            break

    raise ValueError(f"Emotion not found for utterance ID: {utt_id}")


def get_id(file_path: str) -> str:
    id = sha256_base62(file_path)
    return id

if __name__ == "__main__":
    ACTIVE_LABELS, ACTIVE_SOURCES = load_index_config()
    files = []

    sources = {
        "ravdess": get_from_ravdess,
        "crema_d": get_from_crema_d,
        "tess": get_from_tess,
        "iemocap": get_from_iemocap,
        "emodb": get_from_emodb,
        "custom": get_from_custom
    }

    for key, func in sources.items():
        if not ACTIVE_SOURCES or key in ACTIVE_SOURCES:
            files.extend(func())

    # Normalize audio and write to CSV
    out_csv = os.path.join(project_path, "internal_data", "index.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    norm_dir = os.path.join(project_path, "internal_data", "normalized")
    os.makedirs(norm_dir, exist_ok=True)

    normalized_rows = []
    skipped_missing = 0
    failed_normalize = 0

    for i, (rel_path, label, file_id, dataset, origin) in enumerate(files, start=1):
        abs_input = os.path.join(project_path, rel_path.lstrip("/"))
        if not os.path.exists(abs_input):
            skipped_missing += 1
            continue

        base_sample_id = file_id if file_id else os.path.splitext(os.path.basename(rel_path))[0]
        norm_output_path = os.path.join(norm_dir, f"{base_sample_id}.wav")

        try:
            existing = list_existing_normalized_files(norm_dir, base_sample_id)
            if existing:
                abs_norm, norm_id = existing[0]
            else:
                abs_norm = normalize_wav(abs_input, norm_output_path, MAX_DURATION)
                norm_id = base_sample_id
        except Exception as e:
            failed_normalize += 1
            print(f"[WARN] Normalize failed for {rel_path}: {e}")
            continue

        file_rel = abs_norm.replace(project_path, "")
        if not file_rel.startswith("/"):
            file_rel = "/" + file_rel
        normalized_rows.append([
            file_rel.replace("\\", "/"),
            label,
            norm_id,
            dataset,
            origin
        ])

        if i % 50 == 0 or i == 1 or i == len(files):
            print(f"[{i}/{len(files)}] normalized -> {file_rel}")

    if not normalized_rows:
        raise SystemExit("[ERROR] No normalized files produced; index.csv not written.")

    with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "id", "dataset", "origin"])
        writer.writerows(normalized_rows)

    print(
        f"Success: created index with {len(normalized_rows)} entries "
        f"(skipped_missing={skipped_missing}, failed_normalize={failed_normalize})."
    )
