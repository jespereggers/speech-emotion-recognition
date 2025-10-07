import os
import csv

RAVDESS_LABELS = ["invalid", "neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

def get_ravdess(label_whitelist, project_path):
    matching_files = []

    for root, dirs, files in os.walk(project_path + "/training/RAVDESS"):
        for file in files:
            if file.startswith("03-01") and not "Identifier" in file:
                file_name = os.path.splitext(file)[0]
                label_numb = int(file_name.split("-")[2][1])
                if label_numb in label_whitelist:
                    file_path = os.path.join(root, file).replace(project_path, "")
                    label = RAVDESS_LABELS[label_numb]
                    matching_files.append((file_path, label))

    return matching_files


if __name__ == "__main__":
    project_path = os.path.abspath(__file__).split("scikit_routes")[0]

    # Apply filter
    files = get_ravdess([1, 3, 4, 5], project_path)

    # Write to CSV
    with open(project_path + "/scikit_routes/data/labels.csv", mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label"])
        writer.writerows(files)

    print(f"Saved {len(files)} entries to " + project_path + "/scikit_routes/data/labels.csv")
