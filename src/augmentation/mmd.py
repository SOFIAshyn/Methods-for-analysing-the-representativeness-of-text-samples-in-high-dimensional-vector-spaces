"""Re-export existing drift MMD primitives for the augmentation package."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drift.mmd import l2_normalize, median_heuristic, mmd2_biased, mmd2_unbiased, sqdist_unit  # noqa: E402,F401
