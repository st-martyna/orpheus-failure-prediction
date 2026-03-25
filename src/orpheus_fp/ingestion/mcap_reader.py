"""MCAP file reader for ROS 2 bag data.

Provides lazy-loading streaming access to MCAP files with support for
topic filtering, time range selection, and message deserialization.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Any

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

logger = logging.getLogger(__name__)


@dataclass
class TopicInfo:
    """Information about a topic in the MCAP file."""

    name: str
    message_type: str
    message_count: int
    connections: int = 1
    offered_qos_profiles: list[dict] = field(default_factory=list)


@dataclass
class MessageData:
    """Deserialized message with metadata."""

    topic: str
    timestamp_ns: int
    data: Any
    sequence: int = 0

    @property
    def timestamp_sec(self) -> float:
        """Timestamp in seconds."""
        return self.timestamp_ns / 1e9


class MCAPTopicReader:
    """Streaming reader for MCAP files with lazy loading.

    Provides efficient access to large MCAP files without loading
    everything into memory. Supports topic filtering and time ranges.

    Example:
        >>> reader = MCAPTopicReader("path/to/file.mcap")
        >>> print(reader.get_topic_summary())
        >>> for msg in reader.read_messages(topics=["/orpheus/sensors/imu"]):
        ...     print(msg.timestamp_sec, msg.data)
    """

    def __init__(self, mcap_path: str | Path):
        """Initialize the MCAP reader.

        Args:
            mcap_path: Path to the MCAP file.
        """
        self.mcap_path = Path(mcap_path)
        if not self.mcap_path.exists():
            raise FileNotFoundError(f"MCAP file not found: {self.mcap_path}")

        self._topic_info: dict[str, TopicInfo] | None = None
        self._start_time_ns: int | None = None
        self._end_time_ns: int | None = None
        self._decoder_factory = DecoderFactory()

        # Pre-load summary info
        self._load_summary()

    def _load_summary(self) -> None:
        """Load summary information from the MCAP file."""
        with open(self.mcap_path, "rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()

            if summary is None:
                logger.warning("MCAP file has no summary, scanning file...")
                self._scan_for_summary()
                return

            # Extract topic information
            self._topic_info = {}
            for channel_id, channel in summary.channels.items():
                schema = summary.schemas.get(channel.schema_id)
                msg_type = schema.name if schema else "unknown"

                # Get message count from statistics
                msg_count = 0
                if summary.statistics:
                    msg_count = summary.statistics.channel_message_counts.get(channel_id, 0)

                if channel.topic in self._topic_info:
                    # Multiple channels for same topic
                    self._topic_info[channel.topic].message_count += msg_count
                    self._topic_info[channel.topic].connections += 1
                else:
                    self._topic_info[channel.topic] = TopicInfo(
                        name=channel.topic,
                        message_type=msg_type,
                        message_count=msg_count,
                    )

            # Extract time range
            if summary.statistics:
                self._start_time_ns = summary.statistics.message_start_time
                self._end_time_ns = summary.statistics.message_end_time

    def _scan_for_summary(self) -> None:
        """Scan file for summary if not available in header."""
        self._topic_info = {}
        min_time = float("inf")
        max_time = 0

        with open(self.mcap_path, "rb") as f:
            reader = make_reader(f)
            for schema, channel, message in reader.iter_messages():
                topic = channel.topic
                if topic not in self._topic_info:
                    self._topic_info[topic] = TopicInfo(
                        name=topic,
                        message_type=schema.name if schema else "unknown",
                        message_count=0,
                    )
                self._topic_info[topic].message_count += 1
                min_time = min(min_time, message.log_time)
                max_time = max(max_time, message.log_time)

        self._start_time_ns = int(min_time) if min_time != float("inf") else None
        self._end_time_ns = int(max_time) if max_time > 0 else None

    @property
    def topics(self) -> list[str]:
        """List of all topics in the file."""
        return list(self._topic_info.keys()) if self._topic_info else []

    @property
    def start_time(self) -> float | None:
        """Start time in seconds since epoch."""
        return self._start_time_ns / 1e9 if self._start_time_ns else None

    @property
    def end_time(self) -> float | None:
        """End time in seconds since epoch."""
        return self._end_time_ns / 1e9 if self._end_time_ns else None

    @property
    def duration(self) -> float | None:
        """Duration in seconds."""
        if self._start_time_ns and self._end_time_ns:
            return (self._end_time_ns - self._start_time_ns) / 1e9
        return None

    def get_topic_info(self, topic: str) -> TopicInfo | None:
        """Get information about a specific topic."""
        return self._topic_info.get(topic) if self._topic_info else None

    def get_topic_summary(self) -> str:
        """Get a formatted summary of all topics."""
        if not self._topic_info:
            return "No topics found"

        lines = [
            f"MCAP File: {self.mcap_path.name}",
            f"Duration: {self.duration:.2f}s" if self.duration else "Duration: unknown",
            f"Topics: {len(self._topic_info)}",
            "",
            "Topic Summary:",
            "-" * 80,
        ]

        # Sort by message count descending
        sorted_topics = sorted(
            self._topic_info.values(), key=lambda x: x.message_count, reverse=True
        )

        for info in sorted_topics:
            rate = info.message_count / self.duration if self.duration else 0
            lines.append(f"  {info.name}")
            lines.append(f"    Type: {info.message_type}")
            lines.append(f"    Messages: {info.message_count:,} ({rate:.2f} Hz)")

        return "\n".join(lines)

    def read_messages(
        self,
        topics: list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> Iterator[MessageData]:
        """Read messages from the MCAP file.

        Args:
            topics: List of topics to read. None means all topics.
            start_time: Start time in seconds since epoch.
            end_time: End time in seconds since epoch.

        Yields:
            MessageData objects with deserialized messages.
        """
        start_ns = int(start_time * 1e9) if start_time else None
        end_ns = int(end_time * 1e9) if end_time else None

        with open(self.mcap_path, "rb") as f:
            reader = make_reader(f, decoder_factories=[self._decoder_factory])

            for schema, channel, message, decoded in reader.iter_decoded_messages(
                topics=topics,
                start_time=start_ns,
                end_time=end_ns,
            ):
                yield MessageData(
                    topic=channel.topic,
                    timestamp_ns=message.log_time,
                    data=decoded,
                    sequence=message.sequence,
                )

    def read_topic_as_arrays(
        self,
        topic: str,
        fields: list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        max_messages: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Read a topic and return data as numpy arrays.

        Args:
            topic: Topic to read.
            fields: List of field names to extract. None means all numeric fields.
            start_time: Start time in seconds.
            end_time: End time in seconds.
            max_messages: Maximum number of messages to read.

        Returns:
            Dictionary mapping field names to numpy arrays.
            Always includes 'timestamp' array.
        """
        timestamps = []
        data: dict[str, list] = {}
        count = 0

        for msg in self.read_messages(topics=[topic], start_time=start_time, end_time=end_time):
            timestamps.append(msg.timestamp_sec)

            # Extract fields from message
            msg_data = self._extract_fields(msg.data, fields)
            for field_name, value in msg_data.items():
                if field_name not in data:
                    data[field_name] = []
                data[field_name].append(value)

            count += 1
            if max_messages and count >= max_messages:
                break

        result = {"timestamp": np.array(timestamps)}
        for field_name, values in data.items():
            try:
                result[field_name] = np.array(values)
            except ValueError:
                # Mixed types or nested structures, keep as list
                result[field_name] = np.array(values, dtype=object)

        return result

    def _extract_fields(
        self, msg: Any, fields: list[str] | None = None
    ) -> dict[str, Any]:
        """Extract fields from a ROS 2 message.

        Args:
            msg: Deserialized ROS 2 message.
            fields: Specific fields to extract, or None for all.

        Returns:
            Dictionary of field names to values.
        """
        result = {}

        # Get all slots (fields) of the message
        if hasattr(msg, "__slots__"):
            slots = msg.__slots__
        elif hasattr(msg, "_fields_and_field_types"):
            slots = list(msg._fields_and_field_types.keys())
        else:
            # Try dir() as fallback
            slots = [s for s in dir(msg) if not s.startswith("_")]

        for slot in slots:
            if fields and slot not in fields:
                continue

            try:
                value = getattr(msg, slot)

                # Handle nested messages recursively
                if hasattr(value, "__slots__") or hasattr(value, "_fields_and_field_types"):
                    nested = self._extract_fields(value, None)
                    for nested_name, nested_value in nested.items():
                        result[f"{slot}.{nested_name}"] = nested_value
                else:
                    # Convert arrays/lists to tuples for hashing
                    if hasattr(value, "__iter__") and not isinstance(value, str):
                        value = tuple(value) if len(value) < 100 else list(value)
                    result[slot] = value
            except Exception as e:
                logger.debug(f"Could not extract field {slot}: {e}")

        return result

    def get_topic_timestamps(
        self,
        topic: str,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> np.ndarray:
        """Get all timestamps for a topic.

        Efficient method that only extracts timestamps without deserializing.
        """
        timestamps = []

        with open(self.mcap_path, "rb") as f:
            reader = make_reader(f)

            start_ns = int(start_time * 1e9) if start_time else None
            end_ns = int(end_time * 1e9) if end_time else None

            for schema, channel, message in reader.iter_messages(
                topics=[topic],
                start_time=start_ns,
                end_time=end_ns,
            ):
                timestamps.append(message.log_time / 1e9)

        return np.array(timestamps)


def discover_mcap_files(directory: str | Path) -> list[Path]:
    """Discover all MCAP files in a directory.

    Args:
        directory: Path to search for MCAP files.

    Returns:
        List of paths to MCAP files, sorted by name.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    mcap_files = list(directory.glob("**/*.mcap"))
    return sorted(mcap_files)
