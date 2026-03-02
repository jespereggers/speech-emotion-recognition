import getpass

#LABELS = ["angry", "happy", "neutral", "sad", "fearful", "disgust"]

OPENSMILE_BIN_PATH = f"/home/{getpass.getuser()}/opensmile/build/progsrc/smilextract/SMILExtract"
OPENSMILE_CONF_PATH = f"/home/{getpass.getuser()}/opensmile/config/emobase/emobase.conf"

MODELS_TO_BENCH = ["serm_spec_attn_rnca_rf"]

#DATASETS_TO_INCLUDE = ["tess"]

# ------- Data Aggregation -------

# (1) Index
INDEX_LABELS = ["angry", "happy", "neutral", "sad", "fearful", "disgust"]
INDEX_DB = ["tess", "iemocap", "ravdess", "crema_d", "emodb", "custom"]

# (2) Normalizations

# (3) Manifest
MANIFEST_LABELS = ["angry", "happy", "neutral", "sad", "fearful", "disgust"]
MANIFEST_DB = ["tess", "iemocap", "ravdess", "crema_d", "emodb", "custom"]
