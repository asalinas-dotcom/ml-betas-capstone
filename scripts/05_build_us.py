"""Step 5: WRDS extracts (data/raw/wrds) -> US canonical tables (data/canonical/us)."""
from _bootstrap import show_manifest
from src.data.load_wrds import build

build("us")
show_manifest("us")
