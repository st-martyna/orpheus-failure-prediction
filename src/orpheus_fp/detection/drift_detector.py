"""Sensor drift detection.

Detects gradual changes in sensor behavior including mean drift,
variance changes, and calibration issues using CUSUM and LSTM.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


class DriftType(Enum):
    """Types of sensor drift."""

    MEAN_SHIFT = "mean_shift"
    VARIANCE_CHANGE = "variance_change"
    TREND = "trend"
    CALIBRATION = "calibration"
    CORRELATION_CHANGE = "correlation_change"


@dataclass
class DriftAlert:
    """Alert for detected drift."""

    drift_type: DriftType
    topic: str
    field: str
    timestamp_start: float
    timestamp_end: float
    severity: float  # 0-1 scale
    baseline_value: float
    current_value: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "drift_type": self.drift_type.value,
            "topic": self.topic,
            "field": self.field,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "severity": self.severity,
            "baseline_value": self.baseline_value,
            "current_value": self.current_value,
            "details": self.details,
        }


class CUSUM:
    """Cumulative Sum (CUSUM) change detection algorithm.

    Detects shifts in the mean of a process by accumulating
    deviations from a target value.
    """

    def __init__(
        self,
        threshold: float = 5.0,
        drift_rate: float = 0.5,
    ):
        """Initialize CUSUM detector.

        Args:
            threshold: Detection threshold (in standard deviations).
            drift_rate: Expected drift rate for slack parameter.
        """
        self.threshold = threshold
        self.drift_rate = drift_rate

        self.mean: float = 0.0
        self.std: float = 1.0
        self.cusum_pos: float = 0.0
        self.cusum_neg: float = 0.0
        self.n_samples: int = 0
        self._calibrated: bool = False
        self._calibration_samples: list[float] = []

    def update(self, value: float) -> dict[str, Any]:
        """Update CUSUM with new value.

        Args:
            value: New observation.

        Returns:
            Dict with CUSUM status and detection info.
        """
        if not self._calibrated:
            self._calibration_samples.append(value)
            if len(self._calibration_samples) >= 50:
                self.mean = np.mean(self._calibration_samples)
                self.std = np.std(self._calibration_samples)
                if self.std == 0:
                    self.std = 1.0
                self._calibrated = True
            return {"status": "calibrating", "samples": len(self._calibration_samples)}

        self.n_samples += 1

        # Standardize
        z = (value - self.mean) / self.std

        # Slack parameter
        k = self.drift_rate

        # Update CUSUM
        self.cusum_pos = max(0, self.cusum_pos + z - k)
        self.cusum_neg = max(0, self.cusum_neg - z - k)

        # Check for detection
        pos_alarm = self.cusum_pos > self.threshold
        neg_alarm = self.cusum_neg > self.threshold

        result = {
            "status": "normal",
            "cusum_pos": self.cusum_pos,
            "cusum_neg": self.cusum_neg,
            "z_score": z,
            "value": value,
            "mean": self.mean,
        }

        if pos_alarm:
            result["status"] = "positive_shift"
            result["shift_estimate"] = self.cusum_pos * self.std
        elif neg_alarm:
            result["status"] = "negative_shift"
            result["shift_estimate"] = -self.cusum_neg * self.std

        return result

    def reset(self) -> None:
        """Reset CUSUM accumulators."""
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

    def full_reset(self) -> None:
        """Full reset including calibration."""
        self.reset()
        self._calibrated = False
        self._calibration_samples = []
        self.n_samples = 0


class DriftDetector:
    """Detect sensor drift patterns.

    Uses CUSUM for mean shifts, rolling variance for variance changes,
    and linear regression for trends.

    Example:
        >>> detector = DriftDetector()
        >>> alerts = detector.detect(df, topic="/orpheus/sensors/imu")
    """

    def __init__(
        self,
        cusum_threshold: float = 5.0,
        window_size: int = 100,
        baseline_samples: int = 1000,
        trend_threshold: float = 0.01,
        variance_ratio_threshold: float = 2.0,
    ):
        """Initialize the detector.

        Args:
            cusum_threshold: CUSUM detection threshold.
            window_size: Rolling window size for statistics.
            baseline_samples: Samples to establish baseline.
            trend_threshold: Slope threshold for trend detection.
            variance_ratio_threshold: Variance ratio for change detection.
        """
        self.cusum_threshold = cusum_threshold
        self.window_size = window_size
        self.baseline_samples = baseline_samples
        self.trend_threshold = trend_threshold
        self.variance_ratio_threshold = variance_ratio_threshold

        self._cusum_detectors: dict[str, CUSUM] = {}

    def detect(
        self,
        df: pd.DataFrame,
        topic: str = "",
    ) -> list[DriftAlert]:
        """Detect drift in sensor data.

        Args:
            df: DataFrame with sensor data (timestamp index).
            topic: Topic name for alerts.

        Returns:
            List of DriftAlert objects.
        """
        alerts = []

        # Get timestamp range
        ts_start, ts_end = self._get_timestamp_range(df)

        # Check each numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            values = df[col].values
            valid_values = values[np.isfinite(values)]

            if len(valid_values) < self.baseline_samples:
                continue

            # Mean shift detection
            mean_alerts = self._detect_mean_shift(
                valid_values, topic, col, ts_start, ts_end
            )
            alerts.extend(mean_alerts)

            # Variance change detection
            var_alerts = self._detect_variance_change(
                valid_values, topic, col, ts_start, ts_end
            )
            alerts.extend(var_alerts)

            # Trend detection
            trend_alerts = self._detect_trend(
                valid_values, topic, col, ts_start, ts_end
            )
            alerts.extend(trend_alerts)

        return alerts

    def _get_timestamp_range(self, df: pd.DataFrame) -> tuple[float, float]:
        """Get timestamp range from DataFrame."""
        try:
            ts_start = df.index.min()
            ts_end = df.index.max()
            if hasattr(ts_start, 'timestamp'):
                return ts_start.timestamp(), ts_end.timestamp()
            return float(ts_start), float(ts_end)
        except Exception:
            return 0.0, 0.0

    def _detect_mean_shift(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[DriftAlert]:
        """Detect mean shift using CUSUM."""
        # Create CUSUM detector for this field
        key = f"{topic}:{field}"
        if key not in self._cusum_detectors:
            self._cusum_detectors[key] = CUSUM(threshold=self.cusum_threshold)

        cusum = self._cusum_detectors[key]

        # Process values
        alerts = []
        shift_start = None
        max_cusum = 0

        for i, v in enumerate(values):
            result = cusum.update(v)

            if result["status"] in ("positive_shift", "negative_shift"):
                if shift_start is None:
                    shift_start = i

                max_cusum = max(max_cusum, abs(result.get("shift_estimate", 0)))

        # Create alert if shift detected
        if shift_start is not None:
            baseline_mean = cusum.mean
            current_mean = np.mean(values[shift_start:])
            shift_magnitude = abs(current_mean - baseline_mean)
            severity = min(1.0, shift_magnitude / (cusum.std * 3))

            alerts.append(
                DriftAlert(
                    drift_type=DriftType.MEAN_SHIFT,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=severity,
                    baseline_value=baseline_mean,
                    current_value=current_mean,
                    details={
                        "shift_index": shift_start,
                        "shift_magnitude": shift_magnitude,
                        "baseline_std": cusum.std,
                    },
                )
            )

        return alerts

    def _detect_variance_change(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[DriftAlert]:
        """Detect variance changes using rolling statistics."""
        if len(values) < self.baseline_samples + self.window_size:
            return []

        # Baseline variance
        baseline_var = np.var(values[: self.baseline_samples])
        if baseline_var == 0:
            return []

        # Rolling variance
        rolling_vars = []
        for i in range(self.baseline_samples, len(values) - self.window_size):
            window_var = np.var(values[i : i + self.window_size])
            rolling_vars.append(window_var / baseline_var)

        rolling_vars = np.array(rolling_vars)

        # Find significant variance changes
        high_var_mask = rolling_vars > self.variance_ratio_threshold
        low_var_mask = rolling_vars < 1.0 / self.variance_ratio_threshold

        alerts = []

        if np.any(high_var_mask) or np.any(low_var_mask):
            max_ratio = np.max(rolling_vars)
            min_ratio = np.min(rolling_vars)

            severity = max(
                min(1.0, (max_ratio - 1) / 5),
                min(1.0, (1 - min_ratio) / 0.5),
            )

            alerts.append(
                DriftAlert(
                    drift_type=DriftType.VARIANCE_CHANGE,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=severity,
                    baseline_value=baseline_var,
                    current_value=np.var(values[-self.window_size:]),
                    details={
                        "max_variance_ratio": float(max_ratio),
                        "min_variance_ratio": float(min_ratio),
                        "high_variance_fraction": float(np.mean(high_var_mask)),
                    },
                )
            )

        return alerts

    def _detect_trend(
        self,
        values: np.ndarray,
        topic: str,
        field: str,
        ts_start: float,
        ts_end: float,
    ) -> list[DriftAlert]:
        """Detect linear trends in data."""
        if len(values) < 100:
            return []

        # Fit linear regression
        x = np.arange(len(values))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)

        # Normalize slope by data scale
        data_range = np.ptp(values)
        if data_range == 0:
            return []

        normalized_slope = abs(slope * len(values) / data_range)

        alerts = []

        if normalized_slope > self.trend_threshold and r_value**2 > 0.3:
            # Significant trend detected
            severity = min(1.0, normalized_slope / 0.5)

            alerts.append(
                DriftAlert(
                    drift_type=DriftType.TREND,
                    topic=topic,
                    field=field,
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=severity,
                    baseline_value=values[0],
                    current_value=values[-1],
                    details={
                        "slope": float(slope),
                        "normalized_slope": normalized_slope,
                        "r_squared": r_value**2,
                        "p_value": p_value,
                        "total_change": float(slope * len(values)),
                    },
                )
            )

        return alerts

    def detect_correlation_change(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        field1: str,
        field2: str,
        topic: str = "",
    ) -> list[DriftAlert]:
        """Detect changes in correlation between two sensors.

        Args:
            df1: First sensor DataFrame.
            df2: Second sensor DataFrame.
            field1: Field name in df1.
            field2: Field name in df2.
            topic: Topic name for alerts.

        Returns:
            List of correlation change alerts.
        """
        if field1 not in df1.columns or field2 not in df2.columns:
            return []

        # Align timestamps
        try:
            merged = pd.merge_asof(
                df1[[field1]].reset_index(),
                df2[[field2]].reset_index(),
                on=df1.index.name or "timestamp",
                direction="nearest",
                tolerance=pd.Timedelta("1s"),
            )
        except Exception:
            return []

        values1 = merged[field1].values
        values2 = merged[field2].values

        valid_mask = np.isfinite(values1) & np.isfinite(values2)
        values1 = values1[valid_mask]
        values2 = values2[valid_mask]

        if len(values1) < self.baseline_samples:
            return []

        # Baseline correlation
        baseline_corr = np.corrcoef(
            values1[: self.baseline_samples], values2[: self.baseline_samples]
        )[0, 1]

        # Rolling correlation
        window = self.window_size
        rolling_corrs = []

        for i in range(self.baseline_samples, len(values1) - window):
            corr = np.corrcoef(values1[i : i + window], values2[i : i + window])[0, 1]
            rolling_corrs.append(corr)

        if not rolling_corrs:
            return []

        rolling_corrs = np.array(rolling_corrs)
        corr_changes = np.abs(rolling_corrs - baseline_corr)

        alerts = []

        if np.max(corr_changes) > 0.3:  # Significant correlation change
            ts_start, ts_end = self._get_timestamp_range(df1)
            severity = min(1.0, np.max(corr_changes) / 0.5)

            alerts.append(
                DriftAlert(
                    drift_type=DriftType.CORRELATION_CHANGE,
                    topic=topic,
                    field=f"{field1}:{field2}",
                    timestamp_start=ts_start,
                    timestamp_end=ts_end,
                    severity=severity,
                    baseline_value=baseline_corr,
                    current_value=float(rolling_corrs[-1]),
                    details={
                        "max_correlation_change": float(np.max(corr_changes)),
                        "current_correlation": float(rolling_corrs[-1]),
                    },
                )
            )

        return alerts

    def compute_drift_score(self, df: pd.DataFrame, topic: str = "") -> float:
        """Compute overall drift score (0-1).

        Args:
            df: DataFrame with sensor data.
            topic: Topic name.

        Returns:
            Drift score from 0 (stable) to 1 (severe drift).
        """
        alerts = self.detect(df, topic)

        if not alerts:
            return 0.0

        # Weight by severity
        max_severity = max(a.severity for a in alerts)
        avg_severity = sum(a.severity for a in alerts) / len(alerts)

        return min(1.0, (max_severity * 0.7 + avg_severity * 0.3))

    def reset(self) -> None:
        """Reset all CUSUM detectors."""
        for cusum in self._cusum_detectors.values():
            cusum.full_reset()
        self._cusum_detectors.clear()
