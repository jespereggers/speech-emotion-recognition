#!/usr/bin/env python3
import argparse

from encoders.create_hbr import create_embeddings_for_folder as create_hbr
from encoders.create_smile import create_features as create_smile
from encoders.create_spc import create_embeddings_for_folder as create_spc
from encoders.create_w2v import create_embeddings_for_folder as create_w2v


EMBEDDING_CREATORS = {
    "hbr": create_hbr,
    "smile": create_smile,
    "spc": create_spc,
    "w2v": create_w2v,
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.emb_type == "smile":
        create_smile(args.emb_id, args.config_path)
        return

    if args.config_path is not None:
        raise SystemExit("--config is only supported for emb_type=smile")

    EMBEDDING_CREATORS[args.emb_type](args.emb_id)


if __name__ == "__main__":
    main()
