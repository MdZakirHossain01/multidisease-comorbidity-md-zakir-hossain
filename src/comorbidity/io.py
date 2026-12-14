"""Data loading, hashing, provenance and table writing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import PipelineError

DOWNLOAD_HELP = (
    "Download it from {url}\n"
    "  kaggle datasets download -d iammustafatz/diabetes-prediction-dataset -p data/raw --unzip\n"
    "or run: python scripts/download_data.py --yes"
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_columns(frame: pd.DataFrame, expected: list[str]) -> tuple[pd.DataFrame, dict]:
    """Rename columns to the expected spelling, matching case-insensitively.

    Returns the renamed frame and the ``original -> canonical`` mapping.
    """
    mapping: dict[str, str] = {}
    for name in expected:
        hits = [c for c in frame.columns if str(c).strip().lower() == name.lower()]
        if len(hits) > 1:
            raise PipelineError(f"Ambiguous column '{name}': matches {hits}")
        if not hits:
            raise PipelineError(f"Required column '{name}' not found. Columns: {list(frame.columns)}")
        mapping[hits[0]] = name
    return frame.rename(columns=mapping), mapping


def expected_columns(cfg: dict) -> list[str]:
    data = cfg["data"]
    return data["numeric_columns"] + data["categorical_columns"] + data["target_columns"]


def load_dataset(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Load the local CSV. Nothing is downloaded here."""
    path = Path(cfg["data"]["path"])
    if not path.is_file():
        help_text = DOWNLOAD_HELP.format(url=cfg["data"]["source_url"])
        raise PipelineError(f"Dataset not found at {path}.\n{help_text}")
    try:
        raw = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise PipelineError(f"Could not read {path}: {exc}") from exc
    frame, mapping = canonical_columns(raw, expected_columns(cfg))
    digest = sha256_file(path)
    expected = cfg["data"].get("expected_sha256")
    provenance = {
        "source_url": cfg["data"]["source_url"],
        "download_date": cfg["data"].get("download_date", "not recorded"),
        "file_name": path.name,
        "sha256": digest,
        "matches_recorded_sha256": "not recorded" if not expected else str(digest == expected),
        "rows": len(raw),
        "columns": raw.shape[1],
        "column_names": "; ".join(map(str, raw.columns)),
        "extra_columns_ignored": "; ".join(sorted(set(map(str, raw.columns)) - set(mapping))),
    }
    return frame[expected_columns(cfg)], provenance


def output_dir(cfg: dict, *parts: str) -> Path:
    path = Path(cfg["outputs"]["root"], *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "|" + "---|" * frame.shape[1]]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |"
              for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines) + "\n"


def write_table(cfg: dict, frame: pd.DataFrame, name: str) -> Path:
    """Write ``outputs/tables/<name>.csv`` plus a Markdown copy."""
    folder = output_dir(cfg, "tables")
    csv_path = folder / f"{name}.csv"
    frame.to_csv(csv_path, index=False, float_format="%.6g", lineterminator="\n")
    (folder / f"{name}.md").write_text(markdown_table(frame), encoding="utf-8", newline="\n")
    return csv_path


def write_json(path: str | Path, payload: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=str) + "\n",
                          encoding="utf-8", newline="\n")
