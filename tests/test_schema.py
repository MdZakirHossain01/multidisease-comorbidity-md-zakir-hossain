import pandas as pd
import pytest

from comorbidity.config import PipelineError, load_config, validate_config
from comorbidity.io import canonical_columns, expected_columns, load_dataset
from comorbidity.schema import clean, quality_summary, validate


def test_columns_are_matched_case_insensitively(cfg, frame):
    renamed = frame.rename(columns={"HbA1c_level": "hba1c_LEVEL", "diabetes": "Diabetes"})
    result, mapping = canonical_columns(renamed, expected_columns(cfg))
    assert mapping["hba1c_LEVEL"] == "HbA1c_level"
    assert "diabetes" in result


def test_missing_or_ambiguous_label_is_reported(cfg, frame):
    with pytest.raises(PipelineError, match="heart_disease"):
        canonical_columns(frame.drop(columns="heart_disease"), expected_columns(cfg))
    with pytest.raises(PipelineError, match="Ambiguous"):
        canonical_columns(frame.assign(DIABETES=0), expected_columns(cfg))


@pytest.mark.parametrize("value", [2, None])
def test_non_binary_target_is_rejected(cfg, frame, value):
    broken = frame.astype({"diabetes": "float"})
    broken.loc[0, "diabetes"] = value
    with pytest.raises(PipelineError, match="only 0 and 1"):
        validate(broken, cfg)


def test_duplicates_and_missing_values_are_reported(cfg, frame):
    messy = pd.concat([frame, frame.head(5)], ignore_index=True)
    messy.loc[10, "bmi"] = None
    summary = dict(zip(*quality_summary(messy, cfg).to_numpy().T, strict=True))
    assert summary["exact_duplicate_rows"] >= 4
    assert summary["missing_cells"] == 1
    assert len(clean(messy, cfg)) < len(messy)
    report = validate(messy, cfg).set_index("column")
    assert report.loc["bmi", "missing"] == 1


def test_out_of_range_and_unknown_values_are_counted(cfg, frame):
    frame.loc[0, "age"] = 500
    frame.loc[1, "gender"] = "???"
    report = validate(frame, cfg).set_index("column")
    assert report.loc["age", "invalid_values"] == 1
    assert report.loc["gender", "invalid_values"] == 1


def test_missing_dataset_gives_download_instructions(cfg):
    with pytest.raises(PipelineError, match="kaggle datasets download"):
        load_dataset(cfg)


def test_invalid_configuration_is_rejected(cfg, tmp_path):
    with pytest.raises(PipelineError, match="not found"):
        load_config(tmp_path / "absent.yaml")
    cfg["split"]["test_size"] = 0.9
    with pytest.raises(PipelineError, match="sum below 1"):
        validate_config(cfg)
