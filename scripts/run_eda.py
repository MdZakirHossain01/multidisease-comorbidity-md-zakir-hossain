"""Data audit, descriptive tables and exploratory figures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.config import run_cli  # noqa: E402
from comorbidity.eda import run_eda  # noqa: E402

if __name__ == "__main__":
    run_cli(run_eda, __doc__)
