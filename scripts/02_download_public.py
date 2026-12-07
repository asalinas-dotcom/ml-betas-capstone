"""Step 2: download the free series (FRED default spread, Ken French Japan factors) to data/raw/public."""
from _bootstrap import ROOT  # noqa: F401
from src.data.download_public import download

download(force=False)
