import sys, json, base64, re, os
from pathlib import Path
from env import load_project_env

# load project-wide .env (for OPENAI_API_KEY)
load_project_env()

from openai import OpenAI
from config import LABELS

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

if len(sys.argv) < 2:
    print("Usage: python3 benchmarking/predict_chatgpt.py path/to/audio.wav"); exit(1)

p = Path(sys.argv[1])
if not p.exists():
    print(f"File not found: {p}")
    exit(1)

# --- Build dynamic prompt from LABELS ---
# Example: {"neutral": <float>, "happy": <float>, ...}
label_keys = list(LABELS)
example_kv = ", ".join([f"\"{k}\": <float>" for k in label_keys])
label_list_print = ", ".join([f"\"{k}\"" for k in label_keys])  # for readable prompt

system_prompt = (
    "You are an emotion classifier for short speech recordings. "
    "Use acoustic cues only (prosody, pitch, energy, timing) and ignore lexical content. "
    "Respond with ONLY a compact JSON object on one line with *exactly* these keys:\n"
    "{ " + example_kv + " }\n"
    f"No prose. No extra keys. The keys must be exactly: [{label_list_print}]. "
    "Probabilities must be floats and sum to 1."
)

encoded = base64.b64encode(p.read_bytes()).decode("utf-8")

completion = client.chat.completions.create(
    model="gpt-4o-audio-preview",
    modalities=["text"],  # text-only output
    messages=[
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Classify the emotion and return only the JSON."},
                {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
            ],
        },
    ],
)

content = completion.choices[0].message.content
text = "".join(getattr(part, "text", "") for part in content) if isinstance(content, list) else str(content)

# Best-effort: extract JSON block if anything extra slipped in
m = re.search(r"\{.*\}", text, re.DOTALL)
json_text = m.group(0) if m else text

try:
    obj = json.loads(json_text)

    # Build full dict with all expected labels (missing → 0.0)
    prob_dict = {lbl: float(obj.get(lbl, 0.0)) for lbl in LABELS}

    # Re-normalize if needed
    s = sum(prob_dict.values())
    if s > 0:
        prob_dict = {k: v / s for k, v in prob_dict.items()}

    # EXACT same output style as your RF script: Python dict only
    print(prob_dict)

except Exception:
    # Fallback: print raw block to inspect
    print(json_text)
