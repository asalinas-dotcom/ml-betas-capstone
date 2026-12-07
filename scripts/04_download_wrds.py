"""Step 4: download CRSP, Compustat, the CRSP-Compustat link and Fama-French factors from WRDS
to data/raw/wrds. Safe to stop and re-run: files already saved are skipped.
Approve the Duo push on your phone if WRDS sends one."""
from _bootstrap import ROOT  # noqa: F401
from src.data.download_wrds import download

download(force=False)
