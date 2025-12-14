#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


# This script lives in human/, so the project root is the parent directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_wav_path(row: dict) -> Path:
    """
    Resolve the WAV filepath from a bench.csv row, even if the CSV contains absolute
    paths from a different machine (e.g., /pfs/.../internal_data/...).
    """
    raw = (row.get("filepath") or "").strip()
    sid = (row.get("id") or "").strip()

    # 1) If the raw path exists as-is, use it.
    if raw:
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p

        # 2) If it contains /internal_data/, remap to current project root.
        marker = "/internal_data/"
        idx = raw.find(marker)
        if idx != -1:
            rel = raw[idx + 1 :]  # strip leading '/'
            cand = PROJECT_ROOT / rel
            if cand.exists():
                return cand

        # 3) If it is relative, resolve under project root.
        if not p.is_absolute():
            cand = PROJECT_ROOT / raw.lstrip("/")
            if cand.exists():
                return cand

    # 4) Fallback: use id -> internal_data/normalized/<id>.wav
    if sid:
        cand = PROJECT_ROOT / "internal_data" / "normalized" / f"{sid}.wav"
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve WAV path for row id={sid!r} filepath={raw!r}")


def _resample_linear(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Simple linear resampler for mono float32 audio."""
    if sr_in == sr_out:
        return y.astype(np.float32, copy=False)
    if y.size == 0:
        return y.astype(np.float32, copy=False)

    ratio = float(sr_out) / float(sr_in)
    n_out = int(round(y.shape[0] * ratio))
    x_old = np.linspace(0.0, 1.0, num=y.shape[0], endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
    y_new = np.interp(x_new, x_old, y.astype(np.float64)).astype(np.float32)
    return y_new


def read_wav_mono_resampled(path: Path, target_sr: int) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y_mono = y.mean(axis=1)
    if int(sr) != int(target_sr):
        y_mono = _resample_linear(y_mono, int(sr), int(target_sr))
    return y_mono.astype(np.float32, copy=False)


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Create a single WAV by concatenating: human/commentary/intro.wav, then "
            "human/commentary/1.wav + clip1, human/commentary/2.wav + clip2, ... "
            "based on the order of rows in human/<name>/bench.csv."
        )
    )
    p.add_argument("name", help="Human bench name (reads human/<name>/bench.csv)")
    args = p.parse_args()

    name = (args.name or "").strip()
    if not name:
        print("Error: name must not be empty", file=sys.stderr)
        return 1

    bench_csv = PROJECT_ROOT / "human" / name / "bench.csv"
    if not bench_csv.exists():
        print(f"Error: bench.csv not found: {bench_csv}", file=sys.stderr)
        return 1

    out_wav = PROJECT_ROOT / "human" / name / "bench.wav"
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    with bench_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print(f"Error: no rows in {bench_csv}", file=sys.stderr)
        return 1

    commentary_dir = PROJECT_ROOT / "human" / "commentary"
    intro_path = commentary_dir / "intro.wav"
    if not intro_path.exists():
        print(f"Error: missing intro file: {intro_path}", file=sys.stderr)
        return 1

    # Determine target sample rate from the first clip (to avoid resampling all dataset audio).
    first_path = resolve_wav_path(rows[0])
    info = sf.info(str(first_path))
    target_sr = int(info.samplerate)

    silence_before_commentary_s = 2.0
    silence = np.zeros(int(round(target_sr * silence_before_commentary_s)), dtype=np.float32)

    total_frames = 0
    with sf.SoundFile(str(out_wav), mode="w", samplerate=target_sr, channels=1, subtype="PCM_16") as out_f:
        # 0) intro
        intro = read_wav_mono_resampled(intro_path, target_sr=target_sr)
        out_f.write(intro.reshape(-1, 1))
        total_frames += int(intro.shape[0])

        for i, row in enumerate(rows, start=1):
            lbl = row.get("label", "")
            print(f"{i}: {lbl}")

            # Pause before the number announcement.
            if silence.size:
                out_f.write(silence.reshape(-1, 1))
                total_frames += int(silence.shape[0])

            # 1) commentary/<i>.wav
            c_path = commentary_dir / f"{i}.wav"
            if not c_path.exists():
                print(f"Error: missing commentary file: {c_path}", file=sys.stderr)
                return 1
            c_audio = read_wav_mono_resampled(c_path, target_sr=target_sr)
            out_f.write(c_audio.reshape(-1, 1))
            total_frames += int(c_audio.shape[0])

            # 2) clip audio
            wav_path = resolve_wav_path(row)
            y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            if int(sr) != target_sr:
                raise ValueError(f"Sample-rate mismatch for {wav_path}: {sr} != {target_sr}")
            # to mono
            y_mono = y.mean(axis=1)
            out_f.write(np.asarray(y_mono, dtype=np.float32).reshape(-1, 1))
            total_frames += int(y_mono.shape[0])

            if i == 1 or i == len(rows) or i % 10 == 0:
                sid = row.get("id", "")
                print(f"[{i}/{len(rows)}] appended {sid} ({lbl})")

    seconds = total_frames / float(target_sr) if target_sr else 0.0
    print(f"Wrote {out_wav} (sr={target_sr}, duration={seconds:.2f}s, clips={len(rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
