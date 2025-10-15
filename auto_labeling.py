import os
import csv

LABEL_WHITELIST = ["neutral", "happy", "sad", "angry"]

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

project_path = os.path.abspath(__file__).split("/auto_labeling.py")[0]


def get_from_ravdess():
    if not os.path.isdir(project_path + "/training/RAVDESS"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/RAVDESS"):
        for file in files:
            if file.startswith("03-01") and not "Identifier" in file:
                file_name = os.path.splitext(file)[0]
                file_label = RAVDESS_LABELS[file_name.split("-")[2]]
                if file_label in LABEL_WHITELIST:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label))

    return matching_files


def get_from_crema_d():
    if not os.path.isdir(project_path + "/training/CREMA-D/AudioWAV"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/CREMA-D/AudioWAV"):
        for file in files:
            if ".wav" in file and not "Identifier" in file:
                file_name = os.path.splitext(file)[0]
                file_label = CREMA_D_LABELS[file_name.split("_")[2]]
                if file_label in LABEL_WHITELIST:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label))

    return matching_files


def get_from_tess():
    if not os.path.isdir(project_path + "/training/TESS"):
        return []

    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/TESS"):
        for file in files:
            if ".wav" in file and not "Identifier" in file:
                file_name = os.path.splitext(file)[0]
                file_label = TESS_LABELS[file_name.split("_")[2]]
                if file_label in LABEL_WHITELIST:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    matching_files.append((file_path, file_label))

    return matching_files


if __name__ == "__main__":
    files = []

    for element in get_from_ravdess():
        files.append(element)

    for element in get_from_crema_d():
        files.append(element)

    for element in get_from_tess():
            files.append(element)

    # Write to CSV
    with open(project_path + "/internal_data/labels.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label"])
        writer.writerows(files)

    print(f"Saved {len(files)} entries to " + project_path + "/internal_data/labels.csv")
