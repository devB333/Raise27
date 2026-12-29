"""Lets `python scripts/NN_name.py` import the halluprobe package without installing it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
