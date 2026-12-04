#!/usr/bin/env python3
"""maya.py - the name from before the rename to Mantissa, kept for a while so older scripts and shortcuts still work:
it runs mantissa.py with the same arguments."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, str(Path(__file__).resolve().parent / "mantissa.py"), *sys.argv[1:]]))
