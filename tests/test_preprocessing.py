import numpy as np

from comorbidity.preprocessing import feature_map, feature_names, make_preprocessor

NUMERIC = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL = ["gender", "smoking_history"]


def test_statistics_come_from_training_rows_only(frame):
    train, test = frame.iloc[:400], frame.iloc[400:].copy()
    pre = make_preprocessor(NUMERIC, CATEGORICAL).fit(train[NUMERIC + CATEGORICAL])
    before = pre.named_transformers_["num"].named_steps["scale"].mean_.copy()
    test["age"] = 10_000
    test["gender"] = "Unseen"
    encoded = pre.transform(test[NUMERIC + CATEGORICAL])
    np.testing.assert_array_equal(before, pre.named_transformers_["num"].named_steps["scale"].mean_)
    assert before[0] == np.mean(train["age"])
    gender_columns = [i for i, n in enumerate(feature_names(pre)) if n.startswith("gender_")]
    assert not encoded[:, gender_columns].any()


def test_feature_names_are_stable_and_mapped(frame):
    pre = make_preprocessor(NUMERIC, CATEGORICAL)
    matrix = pre.fit_transform(frame[NUMERIC + CATEGORICAL])
    table = feature_map(pre, CATEGORICAL)
    assert matrix.shape[1] == len(table)
    assert list(table.encoded_feature[:4]) == NUMERIC
    assert set(table.source_column) == set(NUMERIC + CATEGORICAL)


def test_missing_values_are_imputed(frame):
    holes = frame.copy()
    holes.loc[:5, "bmi"] = np.nan
    holes.loc[:5, "gender"] = np.nan
    matrix = make_preprocessor(NUMERIC, CATEGORICAL).fit_transform(holes[NUMERIC + CATEGORICAL])
    assert np.isfinite(matrix).all()
