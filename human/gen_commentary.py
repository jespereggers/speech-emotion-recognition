#!/usr/bin/env python3
"""
Generate audio clips for numbers 1..120 as WAV into ./commentary next to this script.

Uses system TTS: espeak-ng (preferred) or espeak.
Adds a female voice variant and nicer-ish defaults (speed/pitch).
"""

from pathlib import Path
import shutil
import subprocess


def find_tts_binary() -> str:
    for bin_name in ("espeak-ng", "espeak"):
        path = shutil.which(bin_name)
        if path:
            return path
    raise SystemExit(
        "Neither 'espeak-ng' nor 'espeak' found.\n"
        "Install one:\n"
        "  sudo apt update && sudo apt install -y espeak-ng\n"
        "or:\n"
        "  sudo apt install -y espeak"
    )


def synthesize_wav(tts_bin: str, text: str, out_path: Path, voice: str, speed: int, pitch: int, amplitude: int) -> None:
    # -w writes a WAV file directly
    # -v voice (can use variants like en-us+f3)
    # -s speed (words per minute-ish)
    # -p pitch (0..99)
    # -a amplitude/volume (0..200)
    cmd = [
        tts_bin,
        "-v", voice,
        "-s", str(speed),
        "-p", str(pitch),
        "-a", str(amplitude),
        "-w", str(out_path),
        text,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "commentary"
    out_dir.mkdir(exist_ok=True)

    tts_bin = find_tts_binary()

    # Try these in order. If one fails, we fall back.
    voice_candidates = [
        "en-us+f3",
        "en+f3",
        "en-us+f2",
        "en+f2",
        "en-us",
        "en",
    ]

    # Nicer defaults than stock (tweak to taste)
    speed = 160
    pitch = 65
    amplitude = 110

    chosen_voice = None
    for v in voice_candidates:
        try:
            test_file = out_dir / "_voice_test.wav"
            synthesize_wav(tts_bin, "one", test_file, v, speed, pitch, amplitude)
            test_file.unlink(missing_ok=True)
            chosen_voice = v
            break
        except Exception:
            continue

    if not chosen_voice:
        raise SystemExit("Could not find a working espeak voice on this system.")

    for n in range(1, 121):
        out_file = out_dir / f"{n}.wav"
        synthesize_wav(tts_bin, str(n), out_file, chosen_voice, speed, pitch, amplitude)

    print(f"Done. Wrote 120 files to: {out_dir}")
    print(f"Voice used: {chosen_voice} (speed={speed}, pitch={pitch}, amp={amplitude})")


if __name__ == "__main__":
    main()
