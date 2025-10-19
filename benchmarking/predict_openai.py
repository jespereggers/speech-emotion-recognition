import sys, json, base64, re
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv; load_dotenv()

client = OpenAI()

if len(sys.argv) < 2:
    print("Usage: python3 benchmarking/predict_chatgpt.py path/to/audio.wav"); exit(1)

p = Path(sys.argv[1])
if not p.exists(): print(f"File not found: {p}"); exit(1)

encoded = base64.b64encode(p.read_bytes()).decode("utf-8")

completion = client.chat.completions.create(
    model="gpt-4o-audio-preview",      # keep preview model
    modalities=["text"],               # text-only output
    messages=[
        {
            "role":"system",
            "content":(
                "You are an emotion classifier for short speech recordings. "
                "Use acoustic cues only. Respond with ONLY a compact JSON object on one line:\n"
                "{ \"neutral\": <float>, \"happy\": <float>, \"angry\": <float>, \"sad\": <float> }\n"
                "No prose. No keys other than these four. Probabilities must sum to 1."
            ),
        },
        {
            "role":"user",
            "content":[
                {"type":"text","text":"Classify the emotion and return only the JSON."},
                {"type":"input_audio","input_audio":{"data":encoded,"format":"wav"}}
            ]
        }
    ],
)

content = completion.choices[0].message.content
text = "".join(getattr(part,"text","") for part in content) if isinstance(content, list) else str(content)

# Best-effort: extract JSON block if anything extra slipped in
m = re.search(r"\{.*\}", text, re.DOTALL)
json_text = m.group(0) if m else text

try:
    obj = json.loads(json_text)
    # (Optional) normalize / renorm if sums drift
    s = sum(float(obj[k]) for k in ["neutral","happy","angry","sad"])
    if s > 0:
        for k in ["neutral","happy","angry","sad"]:
            obj[k] = float(obj[k]) / s
    print(json.dumps(obj, separators=(",",":")))
except Exception:
    # Fallback: still print raw text so you can inspect
    print(json_text)
