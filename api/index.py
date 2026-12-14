from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
CWD_DIR = Path.cwd().resolve()

for candidate in (str(ROOT_DIR), str(CWD_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from app import app  # noqa: E402, F401
