"""Data pipeline entry point (layers 1 and 2).

    python run_data.py download-wrds   [--force]       US raw extracts from WRDS
    python run_data.py download-public [--force]       FRED default spread, Ken French Japan factors
    python run_data.py build --market jp|us            raw files -> canonical tables
    python run_data.py summary --market jp|us          print the canonical manifest
"""
import argparse
import json
import logging

import config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download-wrds", "download-public", "build", "summary"])
    ap.add_argument("--market", choices=["jp", "us"])
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.command == "download-wrds":
        from src.data.download_wrds import download
        download(force=a.force)
    elif a.command == "download-public":
        from src.data.download_public import download
        download(force=a.force)
    elif a.command in ("build", "summary"):
        if not a.market:
            ap.error("--market is required")
        if a.command == "build":
            if a.market == "jp":
                from src.data.load_bloomberg import build
            else:
                from src.data.load_wrds import build
            build(a.market)
        print(json.dumps(json.loads((config.CANON / a.market / "_manifest.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
