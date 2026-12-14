"""Explicitly download the public Kaggle dataset into data/raw. Nothing else calls this."""

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from comorbidity.io import sha256_file  # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/iammustafatz/diabetes-prediction-dataset"
MEMBER = "diabetes_prediction_dataset.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="confirm the network download")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit(f"This downloads {URL}\nRe-run with --yes to confirm.")
    with urllib.request.urlopen(URL, timeout=120) as response:  # noqa: S310 - fixed https URL
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / MEMBER
    target.write_bytes(archive.read(MEMBER))  # only the expected member is written
    print(f"Saved {target}\nSHA-256 {sha256_file(target)}")


if __name__ == "__main__":
    main()
