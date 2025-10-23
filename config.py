import getpass

LABELS = ["angry", "happy", "neutral", "sad"]
OPENSMILE_BIN_PATH = f"/home/{getpass.getuser()}/opensmile/build/progsrc/smilextract/SMILExtract"
OPENSMILE_CONF_PATH = f"/home/{getpass.getuser()}/opensmile/config/emobase/emobase.conf"

MODELS_TO_BENCH = ["serm_w2v_attn", "serm_w2v_attn_nca_rf"]

DATASETS_TO_INCLUDE = ["tess"]