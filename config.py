import getpass
import json
from pathlib import Path

OPENSMILE_BIN_PATH = f"/home/{getpass.getuser()}/opensmile/build/progsrc/smilextract/SMILExtract"
OPENSMILE_CONF_PATH = f"/home/{getpass.getuser()}/opensmile/config/emobase/emobase.conf"

INDEX_DEFAULT_CONFIG = "config/manifest_default.json"
MANIFEST_DEFAULT_CONFIG = "config/manifest_default.json"

_LABELS_PATH = Path(__file__).resolve().parent / "config" / "labels.json"
if _LABELS_PATH.exists():
    with _LABELS_PATH.open("r", encoding="utf-8") as f:
        _blob = json.load(f)
    LABELS = list(_blob.get("labels", [])) if isinstance(_blob, dict) else []
else:
    LABELS = []
