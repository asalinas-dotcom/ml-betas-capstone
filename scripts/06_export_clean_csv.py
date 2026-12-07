"""Step 6: write the unified clean dataset (both markets, six CSV files) to data/clean.
Run after 03 and/or 05; it exports whichever markets have been built."""
from _bootstrap import ROOT  # noqa: F401
import config
from src.data.unified import export

sizes = export()
print(f"\nFiles in {config.CLEAN}:")
for name, rows in sizes.items():
    mb = (config.CLEAN / name).stat().st_size / 1e6
    print(f"  {name:22s} {rows:>12,} rows  {mb:8.1f} MB")
