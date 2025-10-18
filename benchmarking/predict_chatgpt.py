import sys
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI()

# --- get input path from CLI ---
if len(sys.argv) < 2:
    print("Usage: python3 benchmarking/predict_chatgpt.py path/to/audio.wav")
    sys.exit(1)

audio_path = Path(sys.argv[1])

if not audio_path.exists():
    print(f"File not found: {audio_path}")
    sys.exit(1)

# --- load & base64 encode ---
wav_data = audio_path.read_bytes()
encoded_string = base64.b64encode(wav_data).decode("utf-8")

# --- send request (text-only output) ---
completion = client.chat.completions.create(
    model="gpt-4o-audio-preview",
    modalities=["text"],  # text output only
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this recording?"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": encoded_string, "format": "wav"},
                },
            ],
        }
    ],
)

# --- print only assistant text ---
print(completion.choices[0].message.content)
