"""Real-time stream processing for failure prediction.

Processes incoming sensor messages, extracts features, and
generates alerts in real-time with configurable latency targets.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..detection.ensemble import EnsembleDetector, FailurePrediction, AlertLevel
from ..models.system_graph import SystemGraph

logger = logging.getLogger(__name__)


@dataclass
class TopicBuffer:
    """Circular buffer for topic messages."""

    topic: str
    max_size: int = 1000
    messages: deque = field(default_factory=deque)
    timestamps: deque = field(default_factory=deque)

    def __post_init__(self):
        self.messages = deque(maxlen=self.max_size)
        self.timestamps = deque(maxlen=self.max_size)

    def add(self, timestamp: float, data: dict[str, Any]) -> None:
        """Add message to buffer."""
        self.timestamps.append(timestamp)
        self.messages.append(data)

    def get_dataframe(self) -> pd.DataFrame:
        """Convert buffer to DataFrame."""
        if not self.messages:
            return pd.DataFrame()

        df = pd.DataFrame(list(self.messages))
        df.index = pd.to_datetime(list(self.timestamps), unit="s")
        return df

    def get_timestamps(self) -> np.ndarray:
        """Get timestamps as numpy array."""
        return np.array(list(self.timestamps))

    def clear(self) -> None:
        """Clear the buffer."""
        self.messages.clear()
        self.timestamps.clear()

    @property
    def size(self) -> int:
        """Current buffer size."""
        return len(self.messages)

    @property
    def duration(self) -> float:
        """Time span of buffered data in seconds."""
        if len(self.timestamps) < 2:
            return 0.0
        return self.timestamps[-1] - self.timestamps[0]


@dataclass
class AlertState:
    """State tracking for alert cooldown."""

    last_alert_time: float = 0.0
    last_alert_level: AlertLevel = AlertLevel.INFO
    consecutive_alerts: int = 0


class StreamProcessor:
    """Real-time stream processor for failure prediction.

    Manages topic buffers, runs ensemble detection, and
    generates alerts with configurable cooldown.

    Example:
        >>> processor = StreamProcessor()
        >>> processor.configure_from_system_graph(system_graph)
        >>>
        >>> # Process incoming messages
        >>> for msg in messages:
        ...     alerts = processor.process(msg.topic, msg.timestamp, msg.data)
        ...     for alert in alerts:
        ...         print(f"Alert: {alert}")
    """

    def __init__(
        self,
        buffer_size: int = 1000,
        batch_interval_sec: float = 1.0,
        alert_cooldown_sec: float = 10.0,
        latency_target_ms: float = 100.0,
        on_alert: Callable[[FailurePrediction], None] | None = None,
    ):
        """Initialize stream processor.

        Args:
            buffer_size: Maximum messages per topic buffer.
            batch_interval_sec: Interval between batch predictions.
            alert_cooldown_sec: Minimum time between same-topic alerts.
            latency_target_ms: Target processing latency in milliseconds.
            on_alert: Optional callback for alerts.
        """
        self.buffer_size = buffer_size
        self.batch_interval_sec = batch_interval_sec
        self.alert_cooldown_sec = alert_cooldown_sec
        self.latency_target_ms = latency_target_ms
        self.on_alert = on_alert

        self._buffers: dict[str, TopicBuffer] = {}
        self._alert_states: dict[str, AlertState] = {}
        self._last_batch_time: dict[str, float] = {}
        self._detector = EnsembleDetector()
        self._lock = threading.Lock()

        # Metrics
        self._total_messages = 0
        self._total_predictions = 0
        self._total_alerts = 0
        self._latencies: deque = deque(maxlen=1000)

    def configure_from_system_graph(self, system_graph: SystemGraph) -> None:
        """Configure processor from system graph.

        Args:
            system_graph: SystemGraph with sensor specifications.
        """
        self._detector.configure_from_system_graph(system_graph)

        # Pre-create buffers for known topics
        for topic in system_graph.get_all_topics():
            self._buffers[topic] = TopicBuffer(topic, self.buffer_size)
            self._alert_states[topic] = AlertState()
            self._last_batch_time[topic] = 0.0

    def process(
        self,
        topic: str,
        timestamp: float,
        data: dict[str, Any],
    ) -> list[FailurePrediction]:
        """Process incoming message.

        Args:
            topic: Topic name.
            timestamp: Message timestamp in seconds.
            data: Message data as dictionary.

        Returns:
            List of predictions/alerts generated (may be empty).
        """
        start_time = time.perf_counter()

        with self._lock:
            self._total_messages += 1

            # Ensure buffer exists
            if topic not in self._buffers:
                self._buffers[topic] = TopicBuffer(topic, self.buffer_size)
                self._alert_states[topic] = AlertState()
                self._last_batch_time[topic] = timestamp

            # Add to buffer
            self._buffers[topic].add(timestamp, data)

            # Check if batch interval elapsed
            predictions = []
            if timestamp - self._last_batch_time[topic] >= self.batch_interval_sec:
                self._last_batch_time[topic] = timestamp
                prediction = self._run_prediction(topic)
                if prediction:
                    predictions.append(prediction)

        # Track latency
        latency_ms = (time.perf_counter() - start_time) * 1000
        self._latencies.append(latency_ms)

        return predictions

    def _run_prediction(self, topic: str) -> FailurePrediction | None:
        """Run prediction for topic."""
        buffer = self._buffers[topic]

        if buffer.size < 10:  # Need minimum data
            return None

        df = buffer.get_dataframe()
        timestamps = buffer.get_timestamps()

        try:
            prediction = self._detector.predict(df, timestamps, topic)
            self._total_predictions += 1

            # Check alert conditions
            if self._should_alert(topic, prediction):
                self._total_alerts += 1
                if self.on_alert:
                    self.on_alert(prediction)
                return prediction

        except Exception as e:
            logger.error(f"Prediction failed for {topic}: {e}")

        return None

    def _should_alert(self, topic: str, prediction: FailurePrediction) -> bool:
        """Check if alert should be generated.

        Args:
            topic: Topic name.
            prediction: Prediction result.

        Returns:
            True if alert should be sent.
        """
        state = self._alert_states[topic]

        # Only alert for warning or critical
        if prediction.alert_level == AlertLevel.INFO:
            state.consecutive_alerts = 0
            return False

        # Check cooldown
        time_since_last = prediction.timestamp - state.last_alert_time
        if time_since_last < self.alert_cooldown_sec:
            # Allow escalation during cooldown
            if prediction.alert_level == AlertLevel.CRITICAL and \
               state.last_alert_level == AlertLevel.WARNING:
                pass  # Allow escalation
            else:
                return False

        # Update state
        state.last_alert_time = prediction.timestamp
        state.last_alert_level = prediction.alert_level
        state.consecutive_alerts += 1

        return True

    def get_current_status(self) -> dict[str, Any]:
        """Get current status of all topics.

        Returns:
            Dictionary with status information.
        """
        with self._lock:
            status = {
                "topics": {},
                "summary": {
                    "total_topics": len(self._buffers),
                    "total_messages": self._total_messages,
                    "total_predictions": self._total_predictions,
                    "total_alerts": self._total_alerts,
                },
            }

            for topic, buffer in self._buffers.items():
                status["topics"][topic] = {
                    "buffer_size": buffer.size,
                    "buffer_duration_sec": buffer.duration,
                    "last_message_time": buffer.timestamps[-1] if buffer.timestamps else None,
                }

            # Add latency stats
            if self._latencies:
                latencies = list(self._latencies)
                status["summary"]["latency_mean_ms"] = np.mean(latencies)
                status["summary"]["latency_p99_ms"] = np.percentile(latencies, 99)
                status["summary"]["latency_max_ms"] = np.max(latencies)

            return status

    def get_latest_predictions(self) -> dict[str, FailurePrediction]:
        """Get latest prediction for each topic.

        Returns:
            Dictionary mapping topic to FailurePrediction.
        """
        predictions = {}

        with self._lock:
            for topic, buffer in self._buffers.items():
                if buffer.size >= 10:
                    df = buffer.get_dataframe()
                    timestamps = buffer.get_timestamps()
                    try:
                        predictions[topic] = self._detector.predict(df, timestamps, topic)
                    except Exception:
                        pass

        return predictions

    def reset(self, topic: str | None = None) -> None:
        """Reset processor state.

        Args:
            topic: Specific topic to reset, or None for all.
        """
        with self._lock:
            if topic:
                if topic in self._buffers:
                    self._buffers[topic].clear()
                if topic in self._alert_states:
                    self._alert_states[topic] = AlertState()
            else:
                for buffer in self._buffers.values():
                    buffer.clear()
                self._alert_states = {t: AlertState() for t in self._alert_states}
                self._detector.reset()


class BatchReplayProcessor:
    """Process recorded data in batch with simulated timing.

    Useful for testing and replaying rosbag data.
    """

    def __init__(
        self,
        stream_processor: StreamProcessor,
        speed_multiplier: float = 1.0,
    ):
        """Initialize replay processor.

        Args:
            stream_processor: StreamProcessor instance.
            speed_multiplier: Replay speed (1.0 = realtime).
        """
        self.processor = stream_processor
        self.speed = speed_multiplier

    def replay(
        self,
        messages: list[tuple[str, float, dict]],
        realtime: bool = True,
    ) -> list[FailurePrediction]:
        """Replay messages through processor.

        Args:
            messages: List of (topic, timestamp, data) tuples.
            realtime: Whether to simulate real-time delays.

        Returns:
            List of all predictions generated.
        """
        if not messages:
            return []

        # Sort by timestamp
        messages = sorted(messages, key=lambda x: x[1])

        predictions = []
        last_time = messages[0][1]

        for topic, timestamp, data in messages:
            # Simulate delay if realtime
            if realtime and timestamp > last_time:
                delay = (timestamp - last_time) / self.speed
                if delay > 0 and delay < 10:  # Cap at 10 seconds
                    time.sleep(delay)
                last_time = timestamp

            # Process message
            preds = self.processor.process(topic, timestamp, data)
            predictions.extend(preds)

        return predictions

    def replay_from_dataframes(
        self,
        data: dict[str, pd.DataFrame],
        realtime: bool = False,
    ) -> list[FailurePrediction]:
        """Replay from DataFrames.

        Args:
            data: Dict of topic -> DataFrame with timestamp index.
            realtime: Whether to simulate real-time delays.

        Returns:
            List of predictions.
        """
        messages = []

        for topic, df in data.items():
            for timestamp, row in df.iterrows():
                ts = timestamp.timestamp() if hasattr(timestamp, 'timestamp') else float(timestamp)
                msg_data = row.to_dict()
                messages.append((topic, ts, msg_data))

        return self.replay(messages, realtime)
