"""Evaluate the fitted experiments on the held-out test rows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.config import run_cli  # noqa: E402
from comorbidity.evaluation import evaluate  # noqa: E402

if __name__ == "__main__":
    run_cli(evaluate, __doc__)
