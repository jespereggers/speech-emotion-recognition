from pathlib import Path
import hashlib

project_path = __file__.rsplit("/",2)[0]


def sample_is_bench(file_name: str) -> bool:
    """
    Decide if a sample should go to the benchmark split.

    IMPORTANT: Split by base sample id (group-level), not by individual
    segment id. This prevents leakage where different segments from the
    same original utterance are split across train and benchmark.

    We treat anything after the last underscore as a segment suffix
    and compute the hash on the base part only. Example:
      "abc_3" and "abc_7" both map to base "abc" and will land in the
      same split.
    """
    base = file_name.rsplit("_", 1)[0] if "_" in file_name else file_name
    sample_id = int(hashlib.sha256(base.encode()).hexdigest(), 16)
    return (sample_id % 10) == 1

def iterate_files(directory: str):
    base = Path(directory)
    if not base.exists():
        raise FileNotFoundError(f"Path not found: {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"Not a directory: {base}")

    for path in base.rglob("*"):
        if path.is_file():
            sample_name = str(path).rsplit("/", 1)[-1]
            sample_id = int(hashlib.sha256(sample_name.encode()).hexdigest(), 16)
            if (sample_id%10) == 1:
                print(sample_name)


if __name__ == "__main__":
    iterate_files(project_path + "/internal_data/normalized/")
