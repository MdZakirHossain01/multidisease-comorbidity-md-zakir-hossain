"""Model configuration table, paper comparison, manifest and summary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.config import run_cli  # noqa: E402
from comorbidity.report import build_report  # noqa: E402

if __name__ == "__main__":
    run_cli(build_report, __doc__)
