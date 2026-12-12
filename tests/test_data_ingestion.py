import io

import pandas as pd
import pytest

from driftwatch.data_ingestion import (
    compare_numeric_features,
    load_csv,
    split_reference_current,
    validate_dataset_pair,
)


def test_load_csv_accepts_utf8_bom_and_trims_headers():
    frame = load_csv(b"\xef\xbb\xbf value ,category\n1,a\n2,b\n")
    assert list(frame.columns) == ["value", "category"]
    assert len(frame) == 2


def test_load_csv_accepts_file_like_object():
    frame = load_csv(io.BytesIO(b"x,y\n1,2\n3,4\n"))
    assert frame.shape == (2, 2)


@pytest.mark.parametrize("payload", [b"", b"x,y\n", b"x,x\n1,2\n", b",y\n1,2\n"])
def test_load_csv_rejects_empty_or_invalid_headers(payload):
    with pytest.raises(ValueError):
        load_csv(payload)


def test_load_csv_enforces_size_limit():
    with pytest.raises(ValueError, match="upload limit"):
        load_csv(b"x\n1\n", max_bytes=2)


def test_load_csv_rejects_non_utf8():
    with pytest.raises(ValueError, match="UTF-8"):
        load_csv(b"x\n\xff\n")


def test_split_preserves_order_and_creates_independent_frames():
    original = pd.DataFrame({"x": range(10)})
    reference, current = split_reference_current(original, reference_fraction=0.6)
    assert reference["x"].tolist() == list(range(6))
    assert current["x"].tolist() == list(range(6, 10))
    reference.loc[0, "x"] = 999
    assert original.loc[0, "x"] == 0


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1])
def test_split_rejects_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        split_reference_current(pd.DataFrame({"x": range(10)}), reference_fraction=fraction)


def test_split_requires_two_rows_per_partition():
    with pytest.raises(ValueError):
        split_reference_current(pd.DataFrame({"x": [1, 2, 3, 4]}), reference_fraction=0.25)


def test_pair_validation_aligns_column_order():
    reference = pd.DataFrame({"a": [1, 2], "b": [3, 4], "label": ["x", "y"]})
    current = pd.DataFrame({"label": ["y", "x"], "b": [5, 6], "a": [7, 8]})
    ref, cur, numeric = validate_dataset_pair(reference, current)
    assert list(cur.columns) == ["a", "b", "label"]
    assert numeric == ["a", "b"]


def test_pair_validation_rejects_schema_mismatch_and_no_numeric_columns():
    with pytest.raises(ValueError, match="schemas differ"):
        validate_dataset_pair(pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"b": [1, 2]}))
    with pytest.raises(ValueError, match="No shared numeric"):
        validate_dataset_pair(
            pd.DataFrame({"name": ["a", "b"]}),
            pd.DataFrame({"name": ["c", "d"]}),
        )


def test_compare_numeric_features_returns_all_detector_metrics():
    reference = pd.DataFrame({"stable": [1, 2, 3, 4, 5], "shifted": [1, 2, 3, 4, 5]})
    current = pd.DataFrame({"stable": [1, 2, 3, 4, 5], "shifted": [20, 21, 22, 23, 24]})
    report = compare_numeric_features(reference, current)
    assert report["Feature"].tolist() == ["stable", "shifted"]
    assert {
        "PSI", "KS statistic", "KS p-value", "Wasserstein distance",
        "Jensen-Shannon distance", "Decision",
    }.issubset(report.columns)
    assert report.loc[report["Feature"] == "shifted", "Decision"].iloc[0] == "Drift"


def test_compare_rejects_feature_with_insufficient_finite_values():
    reference = pd.DataFrame({"x": [1.0, float("nan"), float("nan")]})
    current = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="finite numeric values"):
        compare_numeric_features(reference, current)



def test_compare_reports_missing_value_counts_and_finite_sample_sizes():
    reference = pd.DataFrame({"x": [1.0, 2.0, float("nan"), 4.0]})
    current = pd.DataFrame({"x": [1.5, float("nan"), 3.5, float("nan")]})

    report = compare_numeric_features(reference, current)

    assert report.loc[0, "Reference missing"] == 1
    assert report.loc[0, "Current missing"] == 2
    assert report.loc[0, "Reference finite n"] == 3
    assert report.loc[0, "Current finite n"] == 2
