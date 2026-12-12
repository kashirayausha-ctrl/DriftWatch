"""Safe CSV ingestion and reference/current dataset preparation."""
from __future__ import annotations

import csv
import io
from typing import BinaryIO

import numpy as np
import pandas as pd

DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def load_csv(source: bytes | bytearray | BinaryIO, *, max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> pd.DataFrame:
    """Read an uploaded CSV after enforcing size, encoding, and header checks.

    The function accepts raw bytes or a binary file-like object (including
    Streamlit UploadedFile). It does not persist uploaded content to disk.
    """
    if max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer.")
    if isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
    elif hasattr(source, "getvalue"):
        payload = source.getvalue()
    elif hasattr(source, "read"):
        payload = source.read()
    else:
        raise TypeError("source must be bytes or a binary file-like object.")

    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("CSV source must provide bytes.")
    payload = bytes(payload)
    if not payload:
        raise ValueError("The uploaded CSV is empty.")
    if len(payload) > max_bytes:
        raise ValueError(f"CSV exceeds the {max_bytes:,}-byte upload limit.")

    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding (with or without BOM).") from exc

    try:
        header = next(csv.reader(io.StringIO(text, newline="")))
    except (StopIteration, csv.Error) as exc:
        raise ValueError("CSV must contain a valid header row.") from exc

    normalized_header = [name.strip() for name in header]
    if not normalized_header or any(not name for name in normalized_header):
        raise ValueError("CSV column names must be non-empty.")
    duplicates = sorted({name for name in normalized_header if normalized_header.count(name) > 1})
    if duplicates:
        raise ValueError(f"CSV contains duplicate column names: {', '.join(duplicates)}.")

    try:
        frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    frame.columns = normalized_header
    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise ValueError("CSV contains a header but no data rows.")
    return frame


def split_reference_current(
    frame: pd.DataFrame, *, reference_fraction: float = 0.7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows in their existing order; earlier rows form the baseline."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if not 0.0 < reference_fraction < 1.0:
        raise ValueError("reference_fraction must be strictly between 0 and 1.")
    if len(frame) < 4:
        raise ValueError("At least four rows are required to create two usable datasets.")
    split_at = int(len(frame) * reference_fraction)
    if split_at < 2 or len(frame) - split_at < 2:
        raise ValueError("The selected split must leave at least two rows in each dataset.")
    return (
        frame.iloc[:split_at].copy().reset_index(drop=True),
        frame.iloc[split_at:].copy().reset_index(drop=True),
    )


def validate_dataset_pair(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Validate pair schemas and return aligned frames and shared numeric features."""
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise TypeError("reference and current must both be pandas DataFrames.")
    if len(reference) < 2 or len(current) < 2:
        raise ValueError("Reference and current datasets must each contain at least two rows.")
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets cannot be empty.")
    ref_columns, cur_columns = list(reference.columns), list(current.columns)
    if len(set(ref_columns)) != len(ref_columns) or len(set(cur_columns)) != len(cur_columns):
        raise ValueError("Dataset column names must be unique.")
    if set(ref_columns) != set(cur_columns):
        missing = sorted(set(ref_columns) - set(cur_columns))
        extra = sorted(set(cur_columns) - set(ref_columns))
        raise ValueError(f"Dataset schemas differ. Missing from current: {missing}; extra in current: {extra}.")
    current_aligned = current.loc[:, ref_columns].copy()
    numeric_features = [
        name for name in ref_columns
        if pd.api.types.is_numeric_dtype(reference[name])
        and pd.api.types.is_numeric_dtype(current_aligned[name])
        and not pd.api.types.is_bool_dtype(reference[name])
        and not pd.api.types.is_bool_dtype(current_aligned[name])
    ]
    if not numeric_features:
        raise ValueError("No shared numeric columns were found. DriftWatch needs numeric features.")
    return reference.copy(), current_aligned, numeric_features


def compare_numeric_features(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Calculate existing DriftWatch distribution metrics for selected features."""
    from driftwatch.detectors import (
        calculate_psi,
        jensen_shannon_test,
        ks_test,
        wasserstein_test,
    )

    reference, current, available = validate_dataset_pair(reference, current)
    selected = available if features is None else list(features)
    if not selected:
        raise ValueError("Select at least one numeric feature.")
    invalid = sorted(set(selected) - set(available))
    if invalid:
        raise ValueError(f"Selected features are not shared numeric columns: {invalid}.")

    rows: list[dict[str, object]] = []
    for feature in selected:
        ref_raw = pd.to_numeric(reference[feature], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        cur_raw = pd.to_numeric(current[feature], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        reference_missing = int(reference[feature].isna().sum())
        current_missing = int(current[feature].isna().sum())
        ref_values = ref_raw[np.isfinite(ref_raw)]
        cur_values = cur_raw[np.isfinite(cur_raw)]
        if ref_values.size < 2 or cur_values.size < 2:
            raise ValueError(
                f"Feature '{feature}' needs at least two finite numeric values in each dataset."
            )
        psi = calculate_psi(ref_values, cur_values)
        ks_stat, ks_p, ks_drift = ks_test(ref_values, cur_values)
        wasserstein = wasserstein_test(ref_values, cur_values)
        js_distance = jensen_shannon_test(ref_values, cur_values)
        decision = (
            "Drift" if psi >= 0.2 or ks_drift
            else "Possible drift" if psi >= 0.1
            else "No drift"
        )
        rows.append({
            "Feature": feature,
            "Reference missing": reference_missing,
            "Current missing": current_missing,
            "Reference finite n": int(ref_values.size),
            "Current finite n": int(cur_values.size),
            "PSI": psi,
            "KS statistic": ks_stat,
            "KS p-value": ks_p,
            "Wasserstein distance": wasserstein,
            "Jensen-Shannon distance": js_distance,
            "Decision": decision,
        })
    return pd.DataFrame(rows)
