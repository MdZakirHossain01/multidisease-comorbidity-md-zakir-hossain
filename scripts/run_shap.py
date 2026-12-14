"""SHAP explanations for the selected model of each disease."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.config import run_cli  # noqa: E402
from comorbidity.explainability import run_shap  # noqa: E402

if __name__ == "__main__":
    run_cli(run_shap, __doc__)
