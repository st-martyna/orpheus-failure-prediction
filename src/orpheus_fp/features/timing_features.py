"""Timing feature extraction for dropout detection.

Extracts inter-arrival time statistics, gap detection, and rate
analysis features from message timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class TimingFeatures:
    """Container for extracted timing features."""

    # Basic statistics
    mean_interval: float
    std_interval: float
    min_interval: float
    max_interval: float

    # Rate metrics
    actual_rate_hz: float
    expected_rate_hz: float
    rate_deviation: float

    # Gap analysis
    gap_count: int  # Gaps > threshold
    max_gap_ratio: float  # Max gap / expected interval
    gap_fraction: float  # Fraction of intervals that are gaps

    # Jitter
    jitter: float  # Mean absolute deviation from mean
    jitter_ratio: float  # Jitter / expected interval

    # Coverage
    message_count: int
    duration_sec: float
    coverage_ratio: float  # Actual / expected message count

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for DataFrame creation."""
        return {
            "timing_mean_interval": self.mean_interval,
            "timing_std_interval": self.std_interval,
            "timing_min_interval": self.min_interval,
            "timing_max_interval": self.max_interval,
            "timing_actual_rate_hz": self.actual_rate_hz,
            "timing_expected_rate_hz": self.expected_rate_hz,
            "timing_rate_deviation": self.rate_deviation,
            "timing_gap_count": self.gap_count,
            "timing_max_gap_ratio": self.max_gap_ratio,
            "timing_gap_fraction": self.gap_fraction,
            "timing_jitter": self.jitter,
            "timing_jitter_ratio": self.jitter_ratio,
            "timing_message_count": self.message_count,
            "timing_duration_sec": self.duration_sec,
            "timing_coverage_ratio": self.coverage_ratio,
        }

    def to_array(self) -> np.ndarray:
        """Convert to feature array for ML models."""
        return np.array(list(self.to_dict().values()))


class TimingFeatureExtractor:
    """Extract timing features from message timestamps.

    Example:
        >>> extractor = TimingFeatureExtractor(expected_rate_hz=12.5)
        >>> features = extractor.extract(timestamps)
        >>> print(features.actual_rate_hz)
    """

    def __init__(
        self,
        expected_rate_hz: float = 1.0,
        gap_multiplier: float = 3.0,
        min_messages: int = 10,
    ):
        """Initialize the extractor.

        Args:
            expected_rate_hz: Expected message rate in Hz.
            gap_multiplier: Intervals > gap_multiplier * expected are gaps.
            min_messages: Minimum messages required for valid statistics.
        """
        self.expected_rate_hz = expected_rate_hz
        self.expected_interval = 1.0 / expected_rate_hz if expected_rate_hz > 0 else 1.0
        self.gap_multiplier = gap_multiplier
        self.gap_threshold = self.expected_interval * gap_multiplier
        self.min_messages = min_messages

    def extract(self, timestamps: np.ndarray | pd.Series) -> TimingFeatures:
        """Extract timing features from timestamps.

        Args:
            timestamps: Array of timestamps in seconds.

        Returns:
            TimingFeatures dataclass with computed features.
        """
        if isinstance(timestamps, pd.Series):
            timestamps = timestamps.values

        # Handle datetime64
        if np.issubdtype(timestamps.dtype, np.datetime64):
            timestamps = timestamps.astype("datetime64[ns]").astype(float) / 1e9

        n_messages = len(timestamps)

        # Handle insufficient data
        if n_messages < self.min_messages:
            return self._empty_features(n_messages)

        # Sort timestamps
        timestamps = np.sort(timestamps)

        # Compute inter-arrival times
        intervals = np.diff(timestamps)

        # Filter out zero or negative intervals (duplicates or time jumps)
        valid_intervals = intervals[intervals > 0]

        if len(valid_intervals) < 2:
            return self._empty_features(n_messages)

        # Basic statistics
        mean_interval = np.mean(valid_intervals)
        std_interval = np.std(valid_intervals)
        min_interval = np.min(valid_intervals)
        max_interval = np.max(valid_intervals)

        # Rate metrics
        duration = timestamps[-1] - timestamps[0]
        actual_rate = (n_messages - 1) / duration if duration > 0 else 0
        rate_deviation = (actual_rate - self.expected_rate_hz) / self.expected_rate_hz

        # Gap analysis
        gaps = valid_intervals > self.gap_threshold
        gap_count = np.sum(gaps)
        max_gap_ratio = max_interval / self.expected_interval
        gap_fraction = gap_count / len(valid_intervals)

        # Jitter (mean absolute deviation from mean interval)
        jitter = np.mean(np.abs(valid_intervals - mean_interval))
        jitter_ratio = jitter / self.expected_interval

        # Coverage
        expected_messages = duration * self.expected_rate_hz
        coverage_ratio = n_messages / expected_messages if expected_messages > 0 else 0

        return TimingFeatures(
            mean_interval=mean_interval,
            std_interval=std_interval,
            min_interval=min_interval,
            max_interval=max_interval,
            actual_rate_hz=actual_rate,
            expected_rate_hz=self.expected_rate_hz,
            rate_deviation=rate_deviation,
            gap_count=int(gap_count),
            max_gap_ratio=max_gap_ratio,
            gap_fraction=gap_fraction,
            jitter=jitter,
            jitter_ratio=jitter_ratio,
            message_count=n_messages,
            duration_sec=duration,
            coverage_ratio=coverage_ratio,
        )

    def extract_windowed(
        self,
        timestamps: np.ndarray,
        window_sec: float = 60.0,
        step_sec: float = 30.0,
    ) -> pd.DataFrame:
        """Extract features over sliding windows.

        Args:
            timestamps: Array of timestamps in seconds.
            window_sec: Window duration in seconds.
            step_sec: Step size between windows.

        Returns:
            DataFrame with features for each window.
        """
        if len(timestamps) < self.min_messages:
            return pd.DataFrame()

        timestamps = np.sort(timestamps)
        start = timestamps[0]
        end = timestamps[-1]

        results = []
        window_start = start

        while window_start + window_sec <= end:
            window_end = window_start + window_sec
            mask = (timestamps >= window_start) & (timestamps < window_end)
            window_ts = timestamps[mask]

            if len(window_ts) >= self.min_messages:
                features = self.extract(window_ts)
                result = features.to_dict()
                result["window_start"] = window_start
                result["window_end"] = window_end
                results.append(result)

            window_start += step_sec

        return pd.DataFrame(results)

    def detect_gaps(
        self, timestamps: np.ndarray
    ) -> list[tuple[float, float, float]]:
        """Detect gaps in the timestamp sequence.

        Args:
            timestamps: Array of timestamps in seconds.

        Returns:
            List of (gap_start, gap_end, gap_duration) tuples.
        """
        if len(timestamps) < 2:
            return []

        timestamps = np.sort(timestamps)
        intervals = np.diff(timestamps)

        gaps = []
        for i, interval in enumerate(intervals):
            if interval > self.gap_threshold:
                gaps.append((timestamps[i], timestamps[i + 1], interval))

        return gaps

    def compute_rate_over_time(
        self,
        timestamps: np.ndarray,
        window_sec: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute instantaneous rate over time.

        Args:
            timestamps: Array of timestamps in seconds.
            window_sec: Window for rate computation.

        Returns:
            Tuple of (time_centers, rates) arrays.
        """
        if len(timestamps) < self.min_messages:
            return np.array([]), np.array([])

        timestamps = np.sort(timestamps)
        start = timestamps[0]
        end = timestamps[-1]

        times = []
        rates = []
        t = start + window_sec / 2

        while t < end - window_sec / 2:
            mask = (timestamps >= t - window_sec / 2) & (timestamps < t + window_sec / 2)
            count = np.sum(mask)
            rate = count / window_sec
            times.append(t)
            rates.append(rate)
            t += window_sec / 2

        return np.array(times), np.array(rates)

    def _empty_features(self, n_messages: int) -> TimingFeatures:
        """Return empty features for insufficient data."""
        return TimingFeatures(
            mean_interval=np.nan,
            std_interval=np.nan,
            min_interval=np.nan,
            max_interval=np.nan,
            actual_rate_hz=0.0,
            expected_rate_hz=self.expected_rate_hz,
            rate_deviation=-1.0,
            gap_count=0,
            max_gap_ratio=0.0,
            gap_fraction=0.0,
            jitter=np.nan,
            jitter_ratio=np.nan,
            message_count=n_messages,
            duration_sec=0.0,
            coverage_ratio=0.0,
        )


def analyze_timing_patterns(
    timestamps: np.ndarray,
    expected_rate_hz: float,
) -> dict[str, Any]:
    """Comprehensive timing pattern analysis.

    Args:
        timestamps: Array of timestamps.
        expected_rate_hz: Expected message rate.

    Returns:
        Dictionary with detailed timing analysis.
    """
    extractor = TimingFeatureExtractor(expected_rate_hz)
    features = extractor.extract(timestamps)

    # Additional analysis
    timestamps = np.sort(timestamps)
    intervals = np.diff(timestamps)
    valid_intervals = intervals[intervals > 0]

    analysis = {
        "features": features.to_dict(),
        "gaps": extractor.detect_gaps(timestamps),
        "health_score": _compute_timing_health_score(features),
    }

    # Interval distribution
    if len(valid_intervals) > 0:
        analysis["interval_percentiles"] = {
            "p5": np.percentile(valid_intervals, 5),
            "p25": np.percentile(valid_intervals, 25),
            "p50": np.percentile(valid_intervals, 50),
            "p75": np.percentile(valid_intervals, 75),
            "p95": np.percentile(valid_intervals, 95),
        }

        # Normality test (intervals should be roughly normal for healthy sensor)
        if len(valid_intervals) >= 20:
            _, p_value = stats.normaltest(valid_intervals)
            analysis["interval_normality_pvalue"] = p_value

    return analysis


def _compute_timing_health_score(features: TimingFeatures) -> float:
    """Compute overall timing health score (0-1).

    Args:
        features: TimingFeatures object.

    Returns:
        Health score from 0 (bad) to 1 (good).
    """
    if features.message_count < 10:
        return 0.0

    # Component scores (each 0-1, higher is better)
    scores = []

    # Rate score
    rate_score = max(0, 1 - abs(features.rate_deviation))
    scores.append(rate_score)

    # Coverage score
    coverage_score = min(1, features.coverage_ratio)
    scores.append(coverage_score)

    # Gap score (fewer gaps is better)
    gap_score = max(0, 1 - features.gap_fraction * 5)  # Penalize gaps heavily
    scores.append(gap_score)

    # Jitter score (lower jitter is better)
    jitter_score = max(0, 1 - features.jitter_ratio)
    scores.append(jitter_score)

    # Weighted average
    weights = [0.3, 0.3, 0.25, 0.15]
    return sum(s * w for s, w in zip(scores, weights))
