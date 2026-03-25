"""Ensemble anomaly detection combining multiple detectors.

Combines corruption, dropout, and drift detection into a unified
failure prediction score with configurable weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from .corruption_detector import CorruptionDetector, CorruptionAlert
from .dropout_detector import DropoutDetector, DropoutAlert
from .drift_detector import DriftDetector, DriftAlert


class AlertLevel(Enum):
    """Severity levels for alerts."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class FailurePrediction:
    """Combined failure prediction result."""

    topic: str
    timestamp: float
    overall_score: float  # 0-1, higher = more anomalous
    alert_level: AlertLevel
    corruption_score: float
    dropout_score: float
    drift_score: float
    corruption_alerts: list[CorruptionAlert]
    dropout_alerts: list[DropoutAlert]
    drift_alerts: list[DriftAlert]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "topic": self.topic,
            "timestamp": self.timestamp,
            "overall_score": self.overall_score,
            "alert_level": self.alert_level.value,
            "corruption_score": self.corruption_score,
            "dropout_score": self.dropout_score,
            "drift_score": self.drift_score,
            "corruption_alerts": [a.to_dict() for a in self.corruption_alerts],
            "dropout_alerts": [a.to_dict() for a in self.dropout_alerts],
            "drift_alerts": [a.to_dict() for a in self.drift_alerts],
            "details": self.details,
        }

    @property
    def has_alerts(self) -> bool:
        """Check if any alerts were generated."""
        return (
            len(self.corruption_alerts) > 0
            or len(self.dropout_alerts) > 0
            or len(self.drift_alerts) > 0
        )

    @property
    def total_alert_count(self) -> int:
        """Total number of alerts."""
        return (
            len(self.corruption_alerts)
            + len(self.dropout_alerts)
            + len(self.drift_alerts)
        )


class EnsembleDetector:
    """Combined anomaly detection using multiple detectors.

    Combines corruption, dropout, and drift detection with
    configurable weights to produce a unified failure score.

    Example:
        >>> detector = EnsembleDetector()
        >>> result = detector.predict(df, timestamps, topic="/orpheus/sensors/imu")
        >>> print(f"Score: {result.overall_score}, Level: {result.alert_level}")
    """

    def __init__(
        self,
        corruption_weight: float = 0.40,
        dropout_weight: float = 0.35,
        drift_weight: float = 0.25,
        warning_threshold: float = 0.3,
        critical_threshold: float = 0.6,
        expected_rates: dict[str, float] | None = None,
        value_ranges: dict[str, dict[str, tuple[float, float]]] | None = None,
    ):
        """Initialize ensemble detector.

        Args:
            corruption_weight: Weight for corruption score.
            dropout_weight: Weight for dropout score.
            drift_weight: Weight for drift score.
            warning_threshold: Score threshold for warning.
            critical_threshold: Score threshold for critical.
            expected_rates: Dict of topic -> expected rate Hz.
            value_ranges: Dict of topic -> field -> (min, max) ranges.
        """
        self.corruption_weight = corruption_weight
        self.dropout_weight = dropout_weight
        self.drift_weight = drift_weight
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.expected_rates = expected_rates or {}
        self.value_ranges = value_ranges or {}

        # Normalize weights
        total_weight = corruption_weight + dropout_weight + drift_weight
        self.corruption_weight /= total_weight
        self.dropout_weight /= total_weight
        self.drift_weight /= total_weight

        # Initialize detectors
        self._corruption_detector = CorruptionDetector()
        self._dropout_detectors: dict[str, DropoutDetector] = {}
        self._drift_detector = DriftDetector()

    def predict(
        self,
        df: pd.DataFrame,
        timestamps: np.ndarray | pd.DatetimeIndex | None = None,
        topic: str = "",
    ) -> FailurePrediction:
        """Predict failure status for sensor data.

        Args:
            df: DataFrame with sensor data.
            timestamps: Message timestamps (uses df.index if None).
            topic: Topic name.

        Returns:
            FailurePrediction with combined scores and alerts.
        """
        # Get timestamps
        if timestamps is None:
            if hasattr(df.index, 'values'):
                timestamps = df.index.values
            else:
                timestamps = np.arange(len(df))

        # Get current timestamp
        try:
            current_ts = timestamps[-1]
            if hasattr(current_ts, 'timestamp'):
                current_ts = current_ts.timestamp()
            else:
                current_ts = float(current_ts)
        except Exception:
            current_ts = 0.0

        # Run corruption detection
        value_ranges = self.value_ranges.get(topic, {})
        corruption_alerts = self._corruption_detector.detect(df, topic, value_ranges)
        corruption_score = self._corruption_detector.compute_corruption_score(df, topic)

        # Run dropout detection
        expected_rate = self.expected_rates.get(topic, 1.0)
        if topic not in self._dropout_detectors:
            self._dropout_detectors[topic] = DropoutDetector(expected_rate_hz=expected_rate)
        dropout_detector = self._dropout_detectors[topic]

        dropout_alerts = dropout_detector.detect(timestamps, topic)
        dropout_score = dropout_detector.compute_dropout_score(timestamps, topic)

        # Run drift detection
        drift_alerts = self._drift_detector.detect(df, topic)
        drift_score = self._drift_detector.compute_drift_score(df, topic)

        # Compute overall score
        overall_score = (
            self.corruption_weight * corruption_score
            + self.dropout_weight * dropout_score
            + self.drift_weight * drift_score
        )

        # Determine alert level
        if overall_score >= self.critical_threshold:
            alert_level = AlertLevel.CRITICAL
        elif overall_score >= self.warning_threshold:
            alert_level = AlertLevel.WARNING
        else:
            alert_level = AlertLevel.INFO

        return FailurePrediction(
            topic=topic,
            timestamp=current_ts,
            overall_score=overall_score,
            alert_level=alert_level,
            corruption_score=corruption_score,
            dropout_score=dropout_score,
            drift_score=drift_score,
            corruption_alerts=corruption_alerts,
            dropout_alerts=dropout_alerts,
            drift_alerts=drift_alerts,
            details={
                "weights": {
                    "corruption": self.corruption_weight,
                    "dropout": self.dropout_weight,
                    "drift": self.drift_weight,
                },
                "thresholds": {
                    "warning": self.warning_threshold,
                    "critical": self.critical_threshold,
                },
            },
        )

    def predict_batch(
        self,
        data: dict[str, pd.DataFrame],
        timestamps: dict[str, np.ndarray] | None = None,
    ) -> dict[str, FailurePrediction]:
        """Predict failure status for multiple topics.

        Args:
            data: Dict of topic -> DataFrame.
            timestamps: Optional dict of topic -> timestamps.

        Returns:
            Dict of topic -> FailurePrediction.
        """
        results = {}
        timestamps = timestamps or {}

        for topic, df in data.items():
            ts = timestamps.get(topic)
            results[topic] = self.predict(df, ts, topic)

        return results

    def get_summary(self, predictions: dict[str, FailurePrediction]) -> dict[str, Any]:
        """Get summary of predictions.

        Args:
            predictions: Dict of topic -> FailurePrediction.

        Returns:
            Summary dictionary.
        """
        if not predictions:
            return {"status": "no_data", "topics": 0}

        scores = [p.overall_score for p in predictions.values()]
        alert_counts = {
            "info": sum(1 for p in predictions.values() if p.alert_level == AlertLevel.INFO),
            "warning": sum(1 for p in predictions.values() if p.alert_level == AlertLevel.WARNING),
            "critical": sum(1 for p in predictions.values() if p.alert_level == AlertLevel.CRITICAL),
        }

        # Overall system status
        if alert_counts["critical"] > 0:
            status = "critical"
        elif alert_counts["warning"] > 0:
            status = "warning"
        else:
            status = "healthy"

        return {
            "status": status,
            "topics": len(predictions),
            "mean_score": float(np.mean(scores)),
            "max_score": float(np.max(scores)),
            "alert_counts": alert_counts,
            "critical_topics": [
                t for t, p in predictions.items() if p.alert_level == AlertLevel.CRITICAL
            ],
            "warning_topics": [
                t for t, p in predictions.items() if p.alert_level == AlertLevel.WARNING
            ],
        }

    def configure_from_system_graph(self, system_graph: Any) -> None:
        """Configure detector from SystemGraph.

        Args:
            system_graph: SystemGraph instance with sensor specifications.
        """
        # Set expected rates
        for topic in system_graph.get_all_topics():
            spec = system_graph.get_topic_spec(topic)
            if spec:
                self.expected_rates[topic] = spec.expected_rate_hz

                # Set value ranges
                if topic not in self.value_ranges:
                    self.value_ranges[topic] = {}
                for field_spec in spec.fields:
                    if field_spec.range:
                        self.value_ranges[topic][field_spec.name] = field_spec.range

        # Update thresholds from system graph
        if hasattr(system_graph, 'corruption_thresholds'):
            thresholds = system_graph.corruption_thresholds
            if 'nan_threshold' in thresholds:
                self._corruption_detector.nan_threshold = thresholds['nan_threshold']
            if 'inf_threshold' in thresholds:
                self._corruption_detector.inf_threshold = thresholds['inf_threshold']

    def reset(self) -> None:
        """Reset all detector states."""
        self._drift_detector.reset()
        self._dropout_detectors.clear()


class OnlineEnsemble:
    """Online version of ensemble detector for streaming data.

    Maintains buffers for each topic and provides real-time predictions.
    """

    def __init__(
        self,
        buffer_size: int = 1000,
        batch_interval_sec: float = 1.0,
        **ensemble_kwargs,
    ):
        """Initialize online ensemble.

        Args:
            buffer_size: Maximum messages per topic buffer.
            batch_interval_sec: Interval for batch predictions.
            **ensemble_kwargs: Arguments passed to EnsembleDetector.
        """
        self.buffer_size = buffer_size
        self.batch_interval_sec = batch_interval_sec

        self.detector = EnsembleDetector(**ensemble_kwargs)
        self._buffers: dict[str, list[dict]] = {}
        self._last_prediction_time: dict[str, float] = {}

    def update(
        self,
        topic: str,
        timestamp: float,
        data: dict[str, Any],
    ) -> FailurePrediction | None:
        """Update with new message and optionally return prediction.

        Args:
            topic: Topic name.
            timestamp: Message timestamp.
            data: Message data as dict.

        Returns:
            FailurePrediction if batch interval elapsed, None otherwise.
        """
        # Initialize buffer if needed
        if topic not in self._buffers:
            self._buffers[topic] = []
            self._last_prediction_time[topic] = timestamp

        # Add to buffer
        data["_timestamp"] = timestamp
        self._buffers[topic].append(data)

        # Trim buffer if needed
        if len(self._buffers[topic]) > self.buffer_size:
            self._buffers[topic] = self._buffers[topic][-self.buffer_size:]

        # Check if prediction interval elapsed
        if timestamp - self._last_prediction_time[topic] >= self.batch_interval_sec:
            self._last_prediction_time[topic] = timestamp
            return self._make_prediction(topic)

        return None

    def _make_prediction(self, topic: str) -> FailurePrediction:
        """Make prediction from current buffer."""
        buffer = self._buffers[topic]

        if not buffer:
            return FailurePrediction(
                topic=topic,
                timestamp=0,
                overall_score=0,
                alert_level=AlertLevel.INFO,
                corruption_score=0,
                dropout_score=0,
                drift_score=0,
                corruption_alerts=[],
                dropout_alerts=[],
                drift_alerts=[],
            )

        # Convert buffer to DataFrame
        timestamps = np.array([d["_timestamp"] for d in buffer])
        data = [{k: v for k, v in d.items() if k != "_timestamp"} for d in buffer]
        df = pd.DataFrame(data)
        df.index = pd.to_datetime(timestamps, unit="s")

        return self.detector.predict(df, timestamps, topic)

    def get_all_predictions(self) -> dict[str, FailurePrediction]:
        """Get predictions for all topics."""
        return {topic: self._make_prediction(topic) for topic in self._buffers}

    def clear(self) -> None:
        """Clear all buffers."""
        self._buffers.clear()
        self._last_prediction_time.clear()
        self.detector.reset()
