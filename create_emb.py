#!/usr/bin/env python3
import argparse
from pathlib import Path

from encoders.create_hbr import create_embeddings_for_folder as create_hbr
from encoders.create_hbr import create_single_file as create_hbr_single
from encoders.create_smile import create_features as create_smile
from encoders.create_smile import create_single_file as create_smile_single
from encoders.create_spc import create_embeddings_for_folder as create_spc
from encoders.create_spc import create_single_file as create_spc_single
from encoders.create_w2v import create_embeddings_for_folder as create_w2v
from encoders.create_w2v import create_single_file as create_w2v_single


EMBEDDING_CREATORS = {
    "hbr": create_hbr,
    "smile": create_smile,
    "spc": create_spc,
    "w2v": create_w2v,
}
SINGLE_FILE_CREATORS = {
    "hbr": create_hbr_single,
    "smile": create_smile_single,
    "spc": create_spc_single,
    "w2v": create_w2v_single,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Canonical embedding creation entrypoint.")
    parser.add_argument("emb_type", choices=sorted(EMBEDDING_CREATORS.keys()), help="Embedding family to create")
    parser.add_argument("emb_id", help="Target folder name under internal_data/embeddings")
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Only used for emb_type=smile. OpenSMILE config path; defaults to OPENSMILE_CONF_PATH.",
    )
    parser.add_argument("--single", dest="single_path", default=None, help="Extract features for one audio file instead of the full index.")
    parser.add_argument("--out-dir", dest="out_dir", default=None, help="Output directory for --single mode. Defaults to /tmp/ser_predict_cache/<emb_id>.")
    parser.add_argument("--base-id", dest="base_id", default=None, help="Optional output id override for --single mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.single_path:
        out_dir = Path(args.out_dir) if args.out_dir else Path("/tmp/ser_predict_cache") / args.emb_id
        kwargs = {
            "out_dir": str(out_dir),
            "base_id": args.base_id,
            "skip_existing": False,
        }
        if args.emb_type == "smile":
            kwargs["conf_arg"] = args.config_path
        elif args.config_path is not None:
            raise SystemExit("--config is only supported for emb_type=smile")

        paths = SINGLE_FILE_CREATORS[args.emb_type](args.emb_id, args.single_path, **kwargs)
        for path in paths:
            print(path)
        return

    if args.emb_type == "smile":
        create_smile(args.emb_id, args.config_path)
        return

    if args.config_path is not None:
        raise SystemExit("--config is only supported for emb_type=smile")

    EMBEDDING_CREATORS[args.emb_type](args.emb_id)


if __name__ == "__main__":
    main()
