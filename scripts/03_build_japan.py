"""Step 3: Bloomberg files (data/raw/bloomberg) -> Japanese canonical tables (data/canonical/jp)."""
from _bootstrap import show_manifest
from src.data.load_bloomberg import build

build("jp")
show_manifest("jp")
