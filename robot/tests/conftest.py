"""Makes ``g1_deploy`` importable when the tests run from the repository."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
