from pathlib import Path
import hashlib

project_path = __file__.rsplit("/",2)[0]


def sample_is_bench(file_name: str) -> bool:
    sample_id = int(hashlib.sha256(file_name.encode()).hexdigest(), 16)
    if (sample_id%10) == 1:
        return True
    return False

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
