"""Access the generator's canonical PDS utilities."""

from pathlib import Path
import sys

utils = str(Path(__file__).resolve().parents[2] / "Utils")
if utils not in sys.path:
    sys.path.insert(0, utils)

import pds_zoom
