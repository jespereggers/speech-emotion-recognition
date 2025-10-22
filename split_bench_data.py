import csv
import sys
sys.path.append(".")
from benchmarking.tools import sample_is_bench
from pathlib import Path

project_path = __file__.rsplit("/",1)[0]

MANIFEST = Path(project_path+"/internal_data/manifest.csv")
TARGET = Path(project_path+"/internal_data/manifest_bench.csv")
TMP = Path(project_path+"/tmp.csv")


def split_up_manifest():
    with MANIFEST.open("r", newline="", encoding="utf-8") as src, \
         TARGET.open("w", newline="", encoding="utf-8") as out, \
         TMP.open("w", newline="", encoding="utf-8") as tmp:

        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError("CSV seems empty or malformed")

        writer_out = csv.DictWriter(out, fieldnames=fieldnames)
        writer_tmp = csv.DictWriter(tmp, fieldnames=fieldnames)
        writer_out.writeheader()
        writer_tmp.writeheader()
        

        for row in reader:
            if row["id"] and sample_is_bench(row["id"]):
                writer_out.writerow(row)   # goes to separate CSV
            else:
                writer_tmp.writerow(row)   # stays in original

    # replace source with filtered tmp
    TMP.replace(MANIFEST)


if __name__ == "__main__":
    split_up_manifest()
