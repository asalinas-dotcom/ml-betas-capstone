"""Step 0 (once): install the packages and put the Bloomberg files where the pipeline expects them."""
import shutil
import subprocess
import sys
from pathlib import Path

from _bootstrap import ROOT

# Stop early if VS Code is running another project's Python.
expected = (ROOT / ".venv").resolve()
if Path(sys.prefix).resolve() != expected:
    sys.exit(
        f"\nWrong Python: {sys.executable}\n"
        f"This project needs {expected / 'Scripts' / 'python.exe'}\n"
        "In VS Code: Ctrl+Shift+P > 'Python: Select Interpreter' > pick the .venv inside ML_Betas_Capstone,\n"
        "then close the terminal and run this script again."
    )

if subprocess.call([sys.executable, "-m", "pip", "--version"], stdout=subprocess.DEVNULL) != 0:
    subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])

old, new = ROOT / "Data_Bloomberg", ROOT / "data" / "raw" / "bloomberg"
if old.exists() and not new.exists():
    new.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(old), str(new))
    print(f"Moved {old.name} -> {new}")
print("Bloomberg files in place:", new.exists())
print("Python used:", sys.executable)
