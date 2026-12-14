"""Tune, fit and calibrate every experiment (test rows untouched)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.config import run_cli  # noqa: E402
from comorbidity.pipeline import train  # noqa: E402

if __name__ == "__main__":
    run_cli(train, __doc__)
