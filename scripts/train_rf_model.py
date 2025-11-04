import subprocess, sys

def run(cmd: list[str]):
    p = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    p.communicate()
    if p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)

def main():
    print("\n=== STEP: Training OpenSMILE → Default Classifier ===\n")
    run([
        "python3",
        "scikit_routes/train_default.py"
    ])

    print("\nOpenSMILE training completed successfully!\n")

if __name__ == "__main__":
    main()
