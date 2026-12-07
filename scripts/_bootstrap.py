"""Shared start-up for the scripts in this folder: run from the project root, log to the console."""
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def show_manifest(market: str) -> None:
    import json
    import config
    path = config.CANON / market / "_manifest.json"
    if path.exists():
        print(f"\nCanonical tables in {path.parent}:")
        for table, e in json.loads(path.read_text()).items():
            span = f"{e.get('first', '')} .. {e.get('last', '')}" if "first" in e else ""
            print(f"  {table:16s} {e['rows']:>12,} rows  {span}")
