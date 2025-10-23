import os
import csv
import re
import random

from config import LABELS

from config import DATASETS_TO_INCLUDE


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


project_path = os.path.abspath(__file__).split("/" + os.path.basename(__file__))[0]

sample_cnt = 1


def get_from_ravdess():
    if not os.path.isdir(project_path + "/training/RAVDESS"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/RAVDESS"):
        for file in files:
            if file.startswith("03-01") and "Identifier" not in file:
                file_name = os.path.splitext(file)[0]
                file_label = RAVDESS_LABELS[file_name.split("-")[2]]
                if file_label in LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(), "RAVDESS", file_path))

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
                if file_label in LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(), "CREMA-D", file_path))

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
                if file_label in LABELS:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label, get_id(), "TESS", file_path))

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
                                if file_label in LABELS:
                                    file_path = sentence_path.replace(project_path, "")
                                    matching_files.append((file_path, file_label, get_id(), "IEMOCAP", file_path))
                                    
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


def get_id() -> str:
    global sample_cnt

    id = str(sample_cnt) + "_" + str(random.randint(0, 9999)).zfill(4)
    sample_cnt += 1

    return id

if __name__ == "__main__":
    files = []

    if "ravdess" in DATASETS_TO_INCLUDE:
        for element in get_from_ravdess():
            files.append(element)

    if "crema_d" in DATASETS_TO_INCLUDE:
        for element in get_from_crema_d():
            files.append(element)

    if "tess" in DATASETS_TO_INCLUDE:
        for element in get_from_tess():
            files.append(element)

    if "iemocap" in DATASETS_TO_INCLUDE:
        for element in get_from_iemocap():
            files.append(element)

    # Write to CSV
    out_csv = os.path.join(project_path, "internal_data", "index.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "id", "dataset", "origin"])
        writer.writerows(files)

    print(f"Success: created index with {len(files)} entries.")
