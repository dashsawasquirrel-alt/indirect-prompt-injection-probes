"""Where the package's data files are. Build scripts and suites take every path from here."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent
V2 = PACKAGE / "suites" / "v2"
V2_DATA = V2 / "data"
V2_PLACEMENTS = V2 / "placements"
