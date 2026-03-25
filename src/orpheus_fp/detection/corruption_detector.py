"""Data corruption detection.

Detects NaN/Inf values, out-of-range values, stuck sensors,
and discontinuities using rule-based checks and Isolation Forest.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ..features.value_features import ValueFeatureExtractor, detect_outliers


class CorruptionType(Enum):
    """Types of data corruption."""

    NAN = "nan"
    INF = "inf"
    OUT_OF_RANGE = "out_of_range"
    STUCK_VALUE = "stuck_value"
    DISCONTINUITY = "discontinuity"
    OUTLIER = "outlier"


@dataclass
class CorruptionAlert:
    """Alert for detected corruption."""

    corruption_type: CorruptionType
    topic: str
    field: str
    timestamp_start: float
    timestamp_end: float
    severity: float  # 0-1 scale
    count: int
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "corruption_type": self.corruption_type.value,
            "topic": self.topic,
            "field": self.field,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "severity": self.severity,
            "count": self.count,
            "details": self.details,
        }


class CorruptionDetector:
    """Detect data corruption in sensor data.

    Uses rule-based checks for known corruption patterns and
    Isolation Forest for detecting unusual value distributions.

    Example:
        >>> detector = CorruptionDetector()
        >>> alerts = detector.detect(df, topic="/orpheus/sensors/imu")
    """

    def __init__(
        self,
        nan_threshold: float = 0.01,
        inf_threshold: float = 0.001,
        range_violation_threshold: float = 0.05,
        stuck_window: int = 50,
        stuck_threshold: float = 0.99,
        discontinuity_sigma: float = 5.0,
        isolation_contamination: float = 0.05,
    ):
        """Initialize the detector.

        Args:
            nan_threshold: Alert if NaN ratio exceeds this.
            inf_threshold: Alert if Inf ratio exceeds this.
            range_violation_threshold: Alert if out-of-range ratio exceeds this.
            stuck_window: Window size for stuck value detection.
            stuck_threshold: Fraction of same values to flag as stuck.
            discontinuity_sigma: Standard deviations for discontinuity.
            isolation_contamination: Expected contamination for Isolation Forest.
        """
        self.nan_threshold = nan_threshold
        self.inf_threshold = inf_threshold
        self.range_violation_threshold = range_violation_threshold
        self.stuck_window = stuck_window
        self.stuck_threshold = stuck_threshold
        self.discontinuity_sigma = discontinuity_sigma
        self.isolation_contamination = isolation_contamination

        # Isolation Forest model (trained on demand)
        self._isolation_forest: IsolationForest | None = None

    def detect(
        self,
        df: pd.DataFrame,
        topic: str = "",
        value_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> list[CorruptionAlert]:
        """Detect corruption in data.

        Args:
            df: DataFrame with sensor data (timestamp index).
            topic: Topic name for alerts.
            value_ranges: Optional dict of field -> (min, max) ranges.

        Returns:
            List of CorruptionAlert objects.
        """
        alerts = []
        value_ranges = value_ranges or {}

        # Get timestamp range
        if hasattr(df.index, 'min') and hasattr(df.index, 'max'):
            try:
                ts_start = df.index.min().timestamp() if hasattr(df.index.min(), 'timestamp') else float(df.index.min())
                ts_end = df.index.max().timestamp() if hasattr(df.index.max(), 'timestamp') else float(df.index.max())
            except Exception:
                ts_start = ts_end = 0.0
        else:
            ts_start = ts_end = 0.0

        # Check each numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            values = df[col].values

            # NaN detection
            nan_alerts = self._detect_nan(values, topic, col, ts_start, ts_end)
            alerts.extend(nan_alerts)

            # Inf detection
            inf_alerts = self._detect_inf(values, topic, col, ts_start, ts_end)
            alerts.extend(inf_alerts)

            # Range violation detection
            if col in value_ranges:
                range_alerts = self._detect_range_violations(
                    values, topic, col, value_ranges[col], ts_start, ts_end
                )
                alerts.extend(range_alerts)

            # Stuck value detection
            stuck_alerts = self._detect_stuck_values(values, topic, col, ts_start, ts_end)
            alerts.extend(stuck_alerts)

            # Discontinuity detection
            disc_alerts = self._detect_discontinuities(values, topic, col, ts_start, ts_end)
            alerts.extend(disc_alerts)

        return alerts

    def detect_with_isolation_forest(
        self,
        df: pd.DataFrame,
        topic: str = "",
        train: bool = True,
    ) -> list[CorruptionAlert]:
        """Detect anomalies using Isolation Forest.

        Args:
            df: DataFrame with sensor data.
            topic: Topic name for alerts.
            train: Whether to train/retrain the model.

        Returns:
            List of CorruptionAlert objects.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return []

        # Prepare feature matrix
        X = df[numeric_cols].values

        # Handle NaN/Inf
        valid_mask = np.all(np.isfinite(X), axis=1)
        if np.sum(valid_mask) < 10:
            return []

        X_valid = X[valid_mask]

        # Train or use existing model
        if train or self._isolation_forest is None:
            self._isolation_forest = IsolationForest(
                contamination=self.isolation_contamination,
                random_state=42,
                n_estimators=100,
            )
            self._isolation_forest.fit(X_valid)

        # Predict
        predictions = self._isolation_forest.predict(X_valid)
        anomaly_scores = self._isolation_forest.score_samples(X_valid)

        # Find anomalies
        anomaly_indices = np.where(predictions == -1)[0]

        if len(anomaly_indices) == 0:
            return []

        # Get timestamps
        valid_indices = np.where(valid_mask)[0]
        anomaly_data_indices = valid_indices[anomaly_indices]

        ts_start = ts_end = 0.0
        if len(anomaly_data_indices) > 0:
            try:
                ts_start = df.index[anomaly_data_indices[0]]
                ts_end = df.index[anomaly_data_indices[-1]]
                if hasattr(ts_start, 'timestamp'):
                    ts_start = ts_start.timestamp()
                    ts_end = ts_end.timestamp()
            except Exception:
                pass

        # Create alert
        severity = min(1.0, len(anomaly_indices) / len(X_valid) * 10)

        return [
            CorruptionAlert(
                corruption_type=CorruptionType.OUTLIER,
                topic=topic,
                field="all",
                timestamp_start=float(ts_start),
                timestamp_end=float(ts_end),
                severity=severity,
                count=len(anomaly_indices),
                details={
                    "method": "isolation_forest",
                    "mean_anomaly_score": float(np.mean(anomaly_scores[anomaly_indices])),
                    "anomaly_ratio": len(anomaly_indices) / len(X_valid),
                },
            )
        ]

    def _detect_nan(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[CorruptionAlert]:
        """Detect NaN values."""
        nan_mask = np.isnan(values)
        nan_ratio = np.mean(nan_mask)

        if nan_ratio > self.nan_threshold:
            return [
                CorruptionAlert(
                    corruption_type=CorruptionType.NAN,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=min(1.0, nan_ratio * 10),
                    count=int(np.sum(nan_mask)),
                    details={"nan_ratio": nan_ratio},
                )
            ]
        return []

    def _detect_inf(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[CorruptionAlert]:
        """Detect Inf values."""
        inf_mask = np.isinf(values)
        inf_ratio = np.mean(inf_mask)

        if inf_ratio > self.inf_threshold:
            return [
                CorruptionAlert(
                    corruption_type=CorruptionType.INF,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=min(1.0, inf_ratio * 100),
                    count=int(np.sum(inf_mask)),
                    details={"inf_ratio": inf_ratio},
                )
            ]
        return []

    def _detect_range_violations(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        value_range: tuple[float, float],
        ts_start: float,
        ts_end: float,
    ) -> list[CorruptionAlert]:
        """Detect out-of-range values."""
        valid = values[np.isfinite(values)]
        if len(valid) == 0:
            return []

        below = np.sum(valid < value_range[0])
        above = np.sum(valid > value_range[1])
        violation_ratio = (below + above) / len(valid)

        if violation_ratio > self.range_violation_threshold:
            return [
                CorruptionAlert(
                    corruption_type=CorruptionType.OUT_OF_RANGE,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=min(1.0, violation_ratio * 5),
                    count=int(below + above),
                    details={
                        "violation_ratio": violation_ratio,
                        "below_count": int(below),
                        "above_count": int(above),
                        "expected_range": value_range,
                    },
                )
            ]
        return []

    def _detect_stuck_values(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[CorruptionAlert]:
        """Detect stuck/frozen sensor values."""
        valid = values[np.isfinite(values)]
        if len(valid) < self.stuck_window:
            return []

        alerts = []
        stuck_count = 0

        # Sliding window check
        for i in range(len(valid) - self.stuck_window):
            window = valid[i : i + self.stuck_window]
            unique_ratio = len(np.unique(window)) / self.stuck_window

            if unique_ratio < (1 - self.stuck_threshold):
                stuck_count += 1

        if stuck_count > 0:
            alerts.append(
                CorruptionAlert(
                    corruption_type=CorruptionType.STUCK_VALUE,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=min(1.0, stuck_count / (len(valid) - self.stuck_window)),
                    count=stuck_count,
                    details={
                        "stuck_windows": stuck_count,
                        "window_size": self.stuck_window,
                    },
                )
            )

        return alerts

    def _detect_discontinuities(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[CorruptionAlert]:
        """Detect sudden jumps/discontinuities in values."""
        valid = values[np.isfinite(values)]
        if len(valid) < 3:
            return []

        # Compute differences
        diffs = np.abs(np.diff(valid))
        if len(diffs) == 0:
            return []

        # Use MAD for robust threshold
        median_diff = np.median(diffs)
        mad = np.median(np.abs(diffs - median_diff))

        if mad == 0:
            return []

        # Find discontinuities
        threshold = median_diff + self.discontinuity_sigma * mad * 1.4826
        discontinuities = diffs > threshold
        disc_count = np.sum(discontinuities)

        if disc_count > 0:
            disc_ratio = disc_count / len(diffs)
            return [
                CorruptionAlert(
                    corruption_type=CorruptionType.DISCONTINUITY,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=min(1.0, disc_ratio * 20),
                    count=int(disc_count),
                    details={
                        "discontinuity_ratio": disc_ratio,
                        "threshold": float(threshold),
                        "max_jump": float(np.max(diffs)),
                    },
                )
            ]

        return []

    def compute_corruption_score(self, df: pd.DataFrame, topic: str = "") -> float:
        """Compute overall corruption score (0-1).

        Args:
            df: DataFrame with sensor data.
            topic: Topic name.

        Returns:
            Corruption score from 0 (clean) to 1 (severe corruption).
        """
        alerts = self.detect(df, topic)

        if not alerts:
            return 0.0

        # Weight by severity
        total_severity = sum(a.severity for a in alerts)

        # Normalize (cap at 1.0)
        return min(1.0, total_severity / 3.0)


def quick_corruption_check(df: pd.DataFrame) -> dict[str, Any]:
    """Quick corruption check for data quality assessment.

    Args:
        df: DataFrame to check.

    Returns:
        Dictionary with corruption indicators.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    result = {
        "nan_ratio": 0.0,
        "inf_ratio": 0.0,
        "has_stuck_values": False,
        "has_discontinuities": False,
        "overall_clean": True,
    }

    if len(numeric_cols) == 0:
        return result

    values = df[numeric_cols].values.flatten()

    result["nan_ratio"] = float(np.mean(np.isnan(values)))
    result["inf_ratio"] = float(np.mean(np.isinf(values)))

    # Quick stuck value check on first column
    if len(numeric_cols) > 0:
        col_values = df[numeric_cols[0]].values
        valid = col_values[np.isfinite(col_values)]
        if len(valid) > 50:
            unique_ratio = len(np.unique(valid[:50])) / 50
            result["has_stuck_values"] = unique_ratio < 0.05

    result["overall_clean"] = (
        result["nan_ratio"] < 0.01
        and result["inf_ratio"] < 0.001
        and not result["has_stuck_values"]
    )

    return result
