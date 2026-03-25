"""Value-based feature extraction for corruption and drift detection.

Extracts statistical features from sensor values including distribution
statistics, range violations, and trend indicators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class ValueFeatures:
    """Container for extracted value features."""

    # Basic statistics
    mean: float
    std: float
    min: float
    max: float
    median: float

    # Distribution shape
    skewness: float
    kurtosis: float

    # Validity metrics
    nan_ratio: float
    inf_ratio: float
    zero_ratio: float

    # Range violations
    range_min: float | None
    range_max: float | None
    below_range_ratio: float
    above_range_ratio: float

    # Derivative statistics
    derivative_mean: float
    derivative_std: float
    derivative_max: float

    # Stuck value detection
    unique_ratio: float  # Unique values / total
    mode_ratio: float  # Frequency of most common value

    # Sample info
    sample_count: int
    valid_count: int

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for DataFrame creation."""
        return {
            "value_mean": self.mean,
            "value_std": self.std,
            "value_min": self.min,
            "value_max": self.max,
            "value_median": self.median,
            "value_skewness": self.skewness,
            "value_kurtosis": self.kurtosis,
            "value_nan_ratio": self.nan_ratio,
            "value_inf_ratio": self.inf_ratio,
            "value_zero_ratio": self.zero_ratio,
            "value_below_range_ratio": self.below_range_ratio,
            "value_above_range_ratio": self.above_range_ratio,
            "value_derivative_mean": self.derivative_mean,
            "value_derivative_std": self.derivative_std,
            "value_derivative_max": self.derivative_max,
            "value_unique_ratio": self.unique_ratio,
            "value_mode_ratio": self.mode_ratio,
            "value_sample_count": self.sample_count,
            "value_valid_count": self.valid_count,
        }

    def to_array(self) -> np.ndarray:
        """Convert to feature array for ML models."""
        return np.array(list(self.to_dict().values()))


class ValueFeatureExtractor:
    """Extract statistical features from sensor values.

    Example:
        >>> extractor = ValueFeatureExtractor(value_range=(-10, 10))
        >>> features = extractor.extract(values)
        >>> print(features.mean, features.nan_ratio)
    """

    def __init__(
        self,
        value_range: tuple[float, float] | None = None,
        min_samples: int = 10,
    ):
        """Initialize the extractor.

        Args:
            value_range: Expected (min, max) value range.
            min_samples: Minimum samples for valid statistics.
        """
        self.value_range = value_range
        self.min_samples = min_samples

    def extract(self, values: np.ndarray | pd.Series) -> ValueFeatures:
        """Extract value features from data.

        Args:
            values: Array of sensor values.

        Returns:
            ValueFeatures dataclass with computed features.
        """
        if isinstance(values, pd.Series):
            values = values.values

        # Ensure float type
        values = np.asarray(values, dtype=float)
        n_samples = len(values)

        if n_samples < self.min_samples:
            return self._empty_features(n_samples)

        # NaN and Inf analysis
        nan_mask = np.isnan(values)
        inf_mask = np.isinf(values)
        nan_ratio = np.mean(nan_mask)
        inf_ratio = np.mean(inf_mask)

        # Get valid values
        valid_mask = ~nan_mask & ~inf_mask
        valid_values = values[valid_mask]
        n_valid = len(valid_values)

        if n_valid < self.min_samples:
            return self._empty_features(n_samples, nan_ratio, inf_ratio)

        # Basic statistics
        mean = np.mean(valid_values)
        std = np.std(valid_values)
        min_val = np.min(valid_values)
        max_val = np.max(valid_values)
        median = np.median(valid_values)

        # Distribution shape
        skewness = stats.skew(valid_values) if n_valid >= 8 else 0.0
        kurtosis = stats.kurtosis(valid_values) if n_valid >= 8 else 0.0

        # Zero ratio
        zero_ratio = np.mean(valid_values == 0)

        # Range violations
        below_range_ratio = 0.0
        above_range_ratio = 0.0
        if self.value_range:
            below_range_ratio = np.mean(valid_values < self.value_range[0])
            above_range_ratio = np.mean(valid_values > self.value_range[1])

        # Derivative statistics
        if n_valid >= 2:
            derivatives = np.diff(valid_values)
            derivative_mean = np.mean(np.abs(derivatives))
            derivative_std = np.std(derivatives)
            derivative_max = np.max(np.abs(derivatives))
        else:
            derivative_mean = derivative_std = derivative_max = 0.0

        # Stuck value detection
        unique_values = np.unique(valid_values)
        unique_ratio = len(unique_values) / n_valid

        # Mode ratio (frequency of most common value)
        if len(unique_values) > 0:
            value_counts = pd.Series(valid_values).value_counts()
            mode_ratio = value_counts.iloc[0] / n_valid
        else:
            mode_ratio = 0.0

        return ValueFeatures(
            mean=mean,
            std=std,
            min=min_val,
            max=max_val,
            median=median,
            skewness=skewness,
            kurtosis=kurtosis,
            nan_ratio=nan_ratio,
            inf_ratio=inf_ratio,
            zero_ratio=zero_ratio,
            range_min=self.value_range[0] if self.value_range else None,
            range_max=self.value_range[1] if self.value_range else None,
            below_range_ratio=below_range_ratio,
            above_range_ratio=above_range_ratio,
            derivative_mean=derivative_mean,
            derivative_std=derivative_std,
            derivative_max=derivative_max,
            unique_ratio=unique_ratio,
            mode_ratio=mode_ratio,
            sample_count=n_samples,
            valid_count=n_valid,
        )

    def extract_multi_field(
        self, df: pd.DataFrame, fields: list[str] | None = None
    ) -> dict[str, ValueFeatures]:
        """Extract features from multiple fields.

        Args:
            df: DataFrame with sensor data.
            fields: List of column names to extract. None = all numeric columns.

        Returns:
            Dictionary mapping field names to ValueFeatures.
        """
        if fields is None:
            fields = df.select_dtypes(include=[np.number]).columns.tolist()

        results = {}
        for field in fields:
            if field in df.columns:
                results[field] = self.extract(df[field].values)

        return results

    def extract_windowed(
        self,
        values: np.ndarray,
        timestamps: np.ndarray,
        window_sec: float = 60.0,
        step_sec: float = 30.0,
    ) -> pd.DataFrame:
        """Extract features over sliding windows.

        Args:
            values: Array of sensor values.
            timestamps: Corresponding timestamps.
            window_sec: Window duration in seconds.
            step_sec: Step size between windows.

        Returns:
            DataFrame with features for each window.
        """
        if len(values) < self.min_samples:
            return pd.DataFrame()

        # Sort by timestamp
        sort_idx = np.argsort(timestamps)
        values = values[sort_idx]
        timestamps = timestamps[sort_idx]

        start = timestamps[0]
        end = timestamps[-1]

        results = []
        window_start = start

        while window_start + window_sec <= end:
            window_end = window_start + window_sec
            mask = (timestamps >= window_start) & (timestamps < window_end)
            window_vals = values[mask]

            if len(window_vals) >= self.min_samples:
                features = self.extract(window_vals)
                result = features.to_dict()
                result["window_start"] = window_start
                result["window_end"] = window_end
                results.append(result)

            window_start += step_sec

        return pd.DataFrame(results)

    def _empty_features(
        self,
        n_samples: int,
        nan_ratio: float = 1.0,
        inf_ratio: float = 0.0,
    ) -> ValueFeatures:
        """Return empty features for insufficient data."""
        return ValueFeatures(
            mean=np.nan,
            std=np.nan,
            min=np.nan,
            max=np.nan,
            median=np.nan,
            skewness=np.nan,
            kurtosis=np.nan,
            nan_ratio=nan_ratio,
            inf_ratio=inf_ratio,
            zero_ratio=np.nan,
            range_min=self.value_range[0] if self.value_range else None,
            range_max=self.value_range[1] if self.value_range else None,
            below_range_ratio=np.nan,
            above_range_ratio=np.nan,
            derivative_mean=np.nan,
            derivative_std=np.nan,
            derivative_max=np.nan,
            unique_ratio=np.nan,
            mode_ratio=np.nan,
            sample_count=n_samples,
            valid_count=0,
        )


class RollingValueFeatures:
    """Compute rolling statistics for online processing."""

    def __init__(self, window_size: int = 100, value_range: tuple[float, float] | None = None):
        """Initialize rolling feature calculator.

        Args:
            window_size: Number of samples in rolling window.
            value_range: Expected value range.
        """
        self.window_size = window_size
        self.value_range = value_range
        self.buffer: list[float] = []

    def update(self, value: float) -> dict[str, float] | None:
        """Add a value and compute features if buffer is full.

        Args:
            value: New sensor value.

        Returns:
            Feature dictionary if buffer is full, None otherwise.
        """
        self.buffer.append(value)

        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)

        if len(self.buffer) < self.window_size:
            return None

        # Compute features on full buffer
        extractor = ValueFeatureExtractor(self.value_range)
        features = extractor.extract(np.array(self.buffer))
        return features.to_dict()

    def reset(self) -> None:
        """Clear the buffer."""
        self.buffer = []


def compute_correlation_features(
    df: pd.DataFrame,
    field_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, float]:
    """Compute correlation features between field pairs.

    Args:
        df: DataFrame with sensor data.
        field_pairs: List of (field1, field2) tuples to correlate.
                    None = correlate all numeric pairs.

    Returns:
        Dictionary of correlation features.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if field_pairs is None:
        field_pairs = [
            (c1, c2) for i, c1 in enumerate(numeric_cols) for c2 in numeric_cols[i + 1 :]
        ]

    results = {}
    for f1, f2 in field_pairs:
        if f1 in df.columns and f2 in df.columns:
            valid_mask = df[[f1, f2]].notna().all(axis=1)
            if valid_mask.sum() >= 10:
                corr = df.loc[valid_mask, f1].corr(df.loc[valid_mask, f2])
                results[f"corr_{f1}_{f2}"] = corr

    return results


def detect_outliers(
    values: np.ndarray,
    method: str = "iqr",
    threshold: float = 1.5,
) -> np.ndarray:
    """Detect outliers in values.

    Args:
        values: Array of sensor values.
        method: Detection method ("iqr", "zscore", "mad").
        threshold: Threshold for outlier detection.

    Returns:
        Boolean mask where True indicates outlier.
    """
    valid_mask = np.isfinite(values)
    valid_values = values[valid_mask]

    if len(valid_values) < 10:
        return np.zeros(len(values), dtype=bool)

    outlier_mask = np.zeros(len(values), dtype=bool)

    if method == "iqr":
        q1 = np.percentile(valid_values, 25)
        q3 = np.percentile(valid_values, 75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        outlier_mask[valid_mask] = (valid_values < lower) | (valid_values > upper)

    elif method == "zscore":
        mean = np.mean(valid_values)
        std = np.std(valid_values)
        if std > 0:
            zscores = np.abs((valid_values - mean) / std)
            outlier_mask[valid_mask] = zscores > threshold

    elif method == "mad":
        median = np.median(valid_values)
        mad = np.median(np.abs(valid_values - median))
        if mad > 0:
            modified_zscores = 0.6745 * (valid_values - median) / mad
            outlier_mask[valid_mask] = np.abs(modified_zscores) > threshold

    return outlier_mask
