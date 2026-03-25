"""Sensor dropout detection.

Detects missing messages, timing gaps, and rate degradation
using gap analysis and statistical process control.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..features.timing_features import TimingFeatureExtractor


class DropoutType(Enum):
    """Types of dropout events."""

    GAP = "gap"  # Large time gap between messages
    RATE_DEGRADATION = "rate_degradation"  # Sustained lower rate
    INTERMITTENT = "intermittent"  # Random dropouts
    COMPLETE_LOSS = "complete_loss"  # No messages at all


@dataclass
class DropoutAlert:
    """Alert for detected dropout."""

    dropout_type: DropoutType
    topic: str
    timestamp_start: float
    timestamp_end: float
    duration_sec: float
    severity: float  # 0-1 scale
    expected_messages: int
    actual_messages: int
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "dropout_type": self.dropout_type.value,
            "topic": self.topic,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "duration_sec": self.duration_sec,
            "severity": self.severity,
            "expected_messages": self.expected_messages,
            "actual_messages": self.actual_messages,
            "details": self.details,
        }


class DropoutDetector:
    """Detect sensor dropouts and timing anomalies.

    Uses gap detection and rate monitoring to identify
    periods of missing or degraded data.

    Example:
        >>> detector = DropoutDetector(expected_rate_hz=12.5)
        >>> alerts = detector.detect(timestamps)
    """

    def __init__(
        self,
        expected_rate_hz: float = 1.0,
        gap_multiplier: float = 3.0,
        rate_deviation_threshold: float = 0.5,
        min_gap_duration_sec: float = 0.1,
        min_messages: int = 10,
    ):
        """Initialize the detector.

        Args:
            expected_rate_hz: Expected message rate in Hz.
            gap_multiplier: Multiplier for gap detection threshold.
            rate_deviation_threshold: Rate drop below this fraction triggers alert.
            min_gap_duration_sec: Minimum gap duration to report.
            min_messages: Minimum messages for valid statistics.
        """
        self.expected_rate_hz = expected_rate_hz
        self.expected_interval = 1.0 / expected_rate_hz if expected_rate_hz > 0 else 1.0
        self.gap_multiplier = gap_multiplier
        self.gap_threshold = self.expected_interval * gap_multiplier
        self.rate_deviation_threshold = rate_deviation_threshold
        self.min_gap_duration = min_gap_duration_sec
        self.min_messages = min_messages

        self._timing_extractor = TimingFeatureExtractor(
            expected_rate_hz=expected_rate_hz,
            gap_multiplier=gap_multiplier,
            min_messages=min_messages,
        )

    def detect(
        self,
        timestamps: np.ndarray | pd.Series | pd.DatetimeIndex,
        topic: str = "",
    ) -> list[DropoutAlert]:
        """Detect dropout events in timestamp sequence.

        Args:
            timestamps: Array of message timestamps.
            topic: Topic name for alerts.

        Returns:
            List of DropoutAlert objects.
        """
        # Convert to numpy array of seconds
        timestamps = self._normalize_timestamps(timestamps)

        if len(timestamps) < self.min_messages:
            return self._check_complete_loss(timestamps, topic)

        alerts = []

        # Detect gaps
        gap_alerts = self._detect_gaps(timestamps, topic)
        alerts.extend(gap_alerts)

        # Detect rate degradation
        rate_alerts = self._detect_rate_degradation(timestamps, topic)
        alerts.extend(rate_alerts)

        # Detect intermittent dropouts
        intermittent_alerts = self._detect_intermittent(timestamps, topic)
        alerts.extend(intermittent_alerts)

        return alerts

    def _normalize_timestamps(
        self, timestamps: np.ndarray | pd.Series | pd.DatetimeIndex
    ) -> np.ndarray:
        """Convert timestamps to numpy array of seconds."""
        if isinstance(timestamps, pd.DatetimeIndex):
            return timestamps.values.astype("datetime64[ns]").astype(float) / 1e9
        if isinstance(timestamps, pd.Series):
            if pd.api.types.is_datetime64_any_dtype(timestamps):
                return timestamps.values.astype("datetime64[ns]").astype(float) / 1e9
            return timestamps.values
        if np.issubdtype(timestamps.dtype, np.datetime64):
            return timestamps.astype("datetime64[ns]").astype(float) / 1e9
        return np.asarray(timestamps, dtype=float)

    def _check_complete_loss(
        self,
        timestamps: np.ndarray,
        topic: str,
    ) -> list[DropoutAlert]:
        """Check for complete data loss."""
        if len(timestamps) == 0:
            return [
                DropoutAlert(
                    dropout_type=DropoutType.COMPLETE_LOSS,
                    topic=topic,
                    timestamp_start=0,
                    timestamp_end=0,
                    duration_sec=0,
                    severity=1.0,
                    expected_messages=self.min_messages,
                    actual_messages=0,
                    details={"reason": "no_messages"},
                )
            ]
        return []

    def _detect_gaps(self, timestamps: np.ndarray, topic: str) -> list[DropoutAlert]:
        """Detect large gaps in timestamp sequence."""
        if len(timestamps) < 2:
            return []

        timestamps = np.sort(timestamps)
        intervals = np.diff(timestamps)

        alerts = []
        for i, interval in enumerate(intervals):
            if interval > self.gap_threshold and interval > self.min_gap_duration:
                gap_start = timestamps[i]
                gap_end = timestamps[i + 1]
                expected_msgs = int(interval * self.expected_rate_hz)

                # Severity based on gap size relative to expected
                severity = min(1.0, interval / (self.expected_interval * 10))

                alerts.append(
                    DropoutAlert(
                        dropout_type=DropoutType.GAP,
                        topic=topic,
                        timestamp_start=gap_start,
                        timestamp_end=gap_end,
                        duration_sec=interval,
                        severity=severity,
                        expected_messages=expected_msgs,
                        actual_messages=0,
                        details={
                            "gap_ratio": interval / self.expected_interval,
                            "gap_index": i,
                        },
                    )
                )

        return alerts

    def _detect_rate_degradation(
        self,
        timestamps: np.ndarray,
        topic: str,
    ) -> list[DropoutAlert]:
        """Detect sustained rate degradation periods."""
        if len(timestamps) < self.min_messages * 2:
            return []

        timestamps = np.sort(timestamps)
        duration = timestamps[-1] - timestamps[0]

        if duration <= 0:
            return []

        # Compute rate over windows
        window_sec = max(10.0, duration / 20)  # At least 10 seconds or 5% of data
        rates = []
        window_starts = []

        t = timestamps[0]
        while t + window_sec <= timestamps[-1]:
            mask = (timestamps >= t) & (timestamps < t + window_sec)
            count = np.sum(mask)
            rate = count / window_sec
            rates.append(rate)
            window_starts.append(t)
            t += window_sec / 2  # 50% overlap

        if len(rates) == 0:
            return []

        rates = np.array(rates)
        window_starts = np.array(window_starts)

        # Find periods of sustained low rate
        low_rate_threshold = self.expected_rate_hz * self.rate_deviation_threshold
        low_rate_mask = rates < low_rate_threshold

        alerts = []

        # Find contiguous low-rate periods
        if np.any(low_rate_mask):
            changes = np.diff(low_rate_mask.astype(int))
            starts = np.where(changes == 1)[0] + 1
            ends = np.where(changes == -1)[0] + 1

            # Handle edge cases
            if low_rate_mask[0]:
                starts = np.insert(starts, 0, 0)
            if low_rate_mask[-1]:
                ends = np.append(ends, len(low_rate_mask))

            for start_idx, end_idx in zip(starts, ends):
                if end_idx - start_idx >= 2:  # At least 2 windows
                    period_start = window_starts[start_idx]
                    period_end = window_starts[end_idx - 1] + window_sec
                    period_duration = period_end - period_start
                    avg_rate = np.mean(rates[start_idx:end_idx])

                    expected_msgs = int(period_duration * self.expected_rate_hz)
                    actual_msgs = int(period_duration * avg_rate)

                    severity = 1.0 - (avg_rate / self.expected_rate_hz)

                    alerts.append(
                        DropoutAlert(
                            dropout_type=DropoutType.RATE_DEGRADATION,
                            topic=topic,
                            timestamp_start=period_start,
                            timestamp_end=period_end,
                            duration_sec=period_duration,
                            severity=min(1.0, severity),
                            expected_messages=expected_msgs,
                            actual_messages=actual_msgs,
                            details={
                                "average_rate_hz": avg_rate,
                                "expected_rate_hz": self.expected_rate_hz,
                                "rate_ratio": avg_rate / self.expected_rate_hz,
                            },
                        )
                    )

        return alerts

    def _detect_intermittent(
        self,
        timestamps: np.ndarray,
        topic: str,
    ) -> list[DropoutAlert]:
        """Detect intermittent/random dropout patterns."""
        features = self._timing_extractor.extract(timestamps)

        # High jitter + gaps but not sustained = intermittent
        if features.gap_count > 0 and features.jitter_ratio > 0.5:
            if features.coverage_ratio > 0.5:  # Not complete loss
                severity = min(1.0, features.gap_fraction * 2)

                return [
                    DropoutAlert(
                        dropout_type=DropoutType.INTERMITTENT,
                        topic=topic,
                        timestamp_start=timestamps[0],
                        timestamp_end=timestamps[-1],
                        duration_sec=features.duration_sec,
                        severity=severity,
                        expected_messages=int(features.duration_sec * self.expected_rate_hz),
                        actual_messages=features.message_count,
                        details={
                            "gap_count": features.gap_count,
                            "gap_fraction": features.gap_fraction,
                            "jitter_ratio": features.jitter_ratio,
                            "coverage_ratio": features.coverage_ratio,
                        },
                    )
                ]

        return []

    def compute_dropout_score(
        self,
        timestamps: np.ndarray,
        topic: str = "",
    ) -> float:
        """Compute overall dropout score (0-1).

        Args:
            timestamps: Message timestamps.
            topic: Topic name.

        Returns:
            Dropout score from 0 (healthy) to 1 (severe dropout).
        """
        timestamps = self._normalize_timestamps(timestamps)

        if len(timestamps) < self.min_messages:
            return 1.0

        alerts = self.detect(timestamps, topic)

        if not alerts:
            # Use timing features for subtle issues
            features = self._timing_extractor.extract(timestamps)
            return 1.0 - min(1.0, features.coverage_ratio)

        # Weight by severity and duration
        total_dropout_time = sum(a.duration_sec for a in alerts)
        total_duration = timestamps[-1] - timestamps[0]

        if total_duration <= 0:
            return 1.0

        return min(1.0, total_dropout_time / total_duration)

    def get_rate_profile(
        self,
        timestamps: np.ndarray,
        window_sec: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get rate profile over time.

        Args:
            timestamps: Message timestamps.
            window_sec: Window for rate computation.

        Returns:
            Tuple of (time_centers, rates) arrays.
        """
        return self._timing_extractor.compute_rate_over_time(timestamps, window_sec)


class SPC_DropoutMonitor:
    """Statistical Process Control for dropout monitoring.

    Uses control charts to monitor message rate stability.
    """

    def __init__(
        self,
        expected_rate_hz: float,
        baseline_samples: int = 100,
        sigma_limit: float = 3.0,
    ):
        """Initialize SPC monitor.

        Args:
            expected_rate_hz: Expected message rate.
            baseline_samples: Samples to establish baseline.
            sigma_limit: Control limit in standard deviations.
        """
        self.expected_rate_hz = expected_rate_hz
        self.baseline_samples = baseline_samples
        self.sigma_limit = sigma_limit

        self._baseline_mean: float | None = None
        self._baseline_std: float | None = None
        self._samples: list[float] = []

    def update(self, rate: float) -> dict[str, Any]:
        """Update with new rate observation.

        Args:
            rate: Observed message rate.

        Returns:
            Dict with status and control limits.
        """
        self._samples.append(rate)

        if len(self._samples) < self.baseline_samples:
            return {
                "status": "calibrating",
                "samples": len(self._samples),
                "required": self.baseline_samples,
            }

        # Establish baseline if not set
        if self._baseline_mean is None:
            self._baseline_mean = np.mean(self._samples)
            self._baseline_std = np.std(self._samples)

        # Compute control limits
        ucl = self._baseline_mean + self.sigma_limit * self._baseline_std
        lcl = max(0, self._baseline_mean - self.sigma_limit * self._baseline_std)

        # Check if out of control
        out_of_control = rate < lcl or rate > ucl

        return {
            "status": "out_of_control" if out_of_control else "in_control",
            "rate": rate,
            "mean": self._baseline_mean,
            "ucl": ucl,
            "lcl": lcl,
            "deviation": (rate - self._baseline_mean) / self._baseline_std
            if self._baseline_std > 0
            else 0,
        }

    def reset(self) -> None:
        """Reset the monitor."""
        self._baseline_mean = None
        self._baseline_std = None
        self._samples = []
