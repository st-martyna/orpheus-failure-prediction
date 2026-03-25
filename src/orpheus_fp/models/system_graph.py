"""System graph model for Orpheus vehicle sensor topology.

Defines the relationships between sensors, expected parameters,
and validation rules for the underwater vehicle system.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class SensorType(Enum):
    """Types of sensors in the system."""

    IMU = "imu"
    HEADING = "heading"
    DVL = "dvl"
    CTD = "ctd"
    ALTIMETER = "altimeter"
    BATTERY = "battery"
    HEALTH = "health"
    PASSTHROUGH = "passthrough"
    UNKNOWN = "unknown"


class RelationshipType(Enum):
    """Types of relationships between sensors."""

    DERIVATIVE = "derivative"  # One is derivative of other
    COMPLEMENTARY = "complementary"  # Related but independent measurements
    REDUNDANT = "redundant"  # Same quantity from different sources
    CAUSAL = "causal"  # One affects the other


@dataclass
class FieldSpec:
    """Specification for a message field."""

    name: str
    range: tuple[float, float] | None = None
    units: str | None = None
    is_circular: bool = False  # For angles that wrap
    quality_threshold: float | None = None


@dataclass
class TopicSpec:
    """Specification for a ROS topic."""

    name: str
    sensor_type: SensorType
    expected_rate_hz: float
    rate_tolerance: float = 0.2
    fields: list[FieldSpec] = field(default_factory=list)
    message_type: str | None = None

    @property
    def min_rate_hz(self) -> float:
        """Minimum acceptable rate."""
        return self.expected_rate_hz * (1 - self.rate_tolerance)

    @property
    def max_rate_hz(self) -> float:
        """Maximum acceptable rate."""
        return self.expected_rate_hz * (1 + self.rate_tolerance)

    @property
    def expected_interval_sec(self) -> float:
        """Expected time between messages."""
        return 1.0 / self.expected_rate_hz if self.expected_rate_hz > 0 else float("inf")


@dataclass
class SensorNode:
    """A sensor node in the system graph."""

    name: str
    sensor_type: SensorType
    topics: list[TopicSpec] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)  # Other sensors this depends on
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_topic(self, topic_name: str) -> TopicSpec | None:
        """Get a topic specification by name."""
        for topic in self.topics:
            if topic.name == topic_name:
                return topic
        return None


@dataclass
class SensorRelationship:
    """Relationship between two sensors."""

    sensor1: str
    sensor2: str
    field1: str
    field2: str
    relationship_type: RelationshipType
    tolerance: float = 0.1  # Acceptable deviation


class SystemGraph:
    """Graph model of the Orpheus sensor system.

    Represents the topology of sensors, their expected behaviors,
    and relationships for cross-validation.

    Example:
        >>> graph = SystemGraph.from_config("config/sensor_specs.yaml")
        >>> imu = graph.get_sensor("imu")
        >>> print(imu.topics[0].expected_rate_hz)
        12.5
    """

    def __init__(self):
        """Initialize an empty system graph."""
        self.sensors: dict[str, SensorNode] = {}
        self.relationships: list[SensorRelationship] = []
        self._topic_to_sensor: dict[str, str] = {}

        # Detection thresholds
        self.corruption_thresholds: dict[str, float] = {}
        self.dropout_thresholds: dict[str, float] = {}
        self.drift_thresholds: dict[str, float] = {}

        # Online processing config
        self.online_config: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config_path: str | Path) -> "SystemGraph":
        """Load system graph from YAML configuration.

        Args:
            config_path: Path to sensor_specs.yaml.

        Returns:
            Configured SystemGraph instance.
        """
        config_path = Path(config_path)
        with open(config_path) as f:
            config = yaml.safe_load(f)

        graph = cls()
        graph._load_sensors(config.get("sensors", {}))
        graph._load_relationships(config.get("correlations", []))
        graph._load_thresholds(config.get("detection", {}))
        graph.online_config = config.get("online", {})

        return graph

    @classmethod
    def default(cls) -> "SystemGraph":
        """Create a default system graph for Orpheus.

        Returns:
            SystemGraph with default Orpheus configuration.
        """
        graph = cls()

        # IMU sensor
        imu = SensorNode(
            name="imu",
            sensor_type=SensorType.IMU,
            topics=[
                TopicSpec(
                    name="/orpheus/sensors/imu",
                    sensor_type=SensorType.IMU,
                    expected_rate_hz=12.5,
                    fields=[
                        FieldSpec("linear_acceleration.x", range=(-20, 20), units="m/s^2"),
                        FieldSpec("linear_acceleration.y", range=(-20, 20), units="m/s^2"),
                        FieldSpec("linear_acceleration.z", range=(-20, 20), units="m/s^2"),
                        FieldSpec("angular_velocity.x", range=(-5, 5), units="rad/s"),
                        FieldSpec("angular_velocity.y", range=(-5, 5), units="rad/s"),
                        FieldSpec("angular_velocity.z", range=(-5, 5), units="rad/s"),
                    ],
                )
            ],
        )
        graph.add_sensor(imu)

        # Heading sensor
        heading = SensorNode(
            name="heading",
            sensor_type=SensorType.HEADING,
            topics=[
                TopicSpec(
                    name="/orpheus/sensors/heading",
                    sensor_type=SensorType.HEADING,
                    expected_rate_hz=12.5,
                    fields=[
                        FieldSpec("heading", range=(0, 360), units="degrees", is_circular=True),
                    ],
                )
            ],
        )
        graph.add_sensor(heading)

        # DVL sensors
        dvl = SensorNode(
            name="dvl",
            sensor_type=SensorType.DVL,
            topics=[
                TopicSpec(
                    name="/orpheus/sensors/dvl_velocity",
                    sensor_type=SensorType.DVL,
                    expected_rate_hz=2.5,
                    fields=[
                        FieldSpec("velocity.x", range=(-10, 10), units="m/s"),
                        FieldSpec("velocity.y", range=(-10, 10), units="m/s"),
                        FieldSpec("velocity.z", range=(-10, 10), units="m/s"),
                    ],
                ),
                TopicSpec(
                    name="/orpheus/sensors/dvl_altitude",
                    sensor_type=SensorType.DVL,
                    expected_rate_hz=2.5,
                    fields=[
                        FieldSpec("altitude", range=(0, 200), units="m"),
                    ],
                ),
                TopicSpec(
                    name="/orpheus/sensors/dvl_fom",
                    sensor_type=SensorType.DVL,
                    expected_rate_hz=2.5,
                    fields=[
                        FieldSpec("figure_of_merit", range=(0, 1), quality_threshold=0.8),
                    ],
                ),
            ],
        )
        graph.add_sensor(dvl)

        # CTD sensor
        ctd = SensorNode(
            name="ctd",
            sensor_type=SensorType.CTD,
            topics=[
                TopicSpec(
                    name="/orpheus/environment/sensors/ctd_data",
                    sensor_type=SensorType.CTD,
                    expected_rate_hz=0.25,
                    rate_tolerance=0.5,
                    fields=[
                        FieldSpec("conductivity", range=(0, 70), units="mS/cm"),
                        FieldSpec("temperature", range=(-2, 35), units="C"),
                        FieldSpec("depth", range=(0, 6000), units="m"),
                        FieldSpec("salinity", range=(0, 45), units="PSU"),
                    ],
                )
            ],
        )
        graph.add_sensor(ctd)

        # Altimeter sensor
        altimeter = SensorNode(
            name="altimeter",
            sensor_type=SensorType.ALTIMETER,
            topics=[
                TopicSpec(
                    name="/orpheus/sensors/alt_data",
                    sensor_type=SensorType.ALTIMETER,
                    expected_rate_hz=0.16,
                    rate_tolerance=0.5,
                    fields=[
                        FieldSpec("altitude", range=(0, 200), units="m"),
                    ],
                )
            ],
        )
        graph.add_sensor(altimeter)

        # Battery sensor
        battery = SensorNode(
            name="batteries",
            sensor_type=SensorType.BATTERY,
            topics=[
                TopicSpec(
                    name="/orpheus/platform/batteries",
                    sensor_type=SensorType.BATTERY,
                    expected_rate_hz=4.0,
                    fields=[
                        FieldSpec("voltage", range=(20, 60), units="V"),
                        FieldSpec("current", range=(-50, 50), units="A"),
                        FieldSpec("state_of_charge", range=(0, 100), units="%"),
                    ],
                )
            ],
        )
        graph.add_sensor(battery)

        # Health sensor
        health = SensorNode(
            name="lowbrain_health",
            sensor_type=SensorType.HEALTH,
            topics=[
                TopicSpec(
                    name="/orpheus/platform/lowbrain_health",
                    sensor_type=SensorType.HEALTH,
                    expected_rate_hz=4.0,
                )
            ],
        )
        graph.add_sensor(health)

        # Add relationships
        graph.add_relationship(
            SensorRelationship(
                sensor1="heading",
                sensor2="imu",
                field1="heading",
                field2="angular_velocity.z",
                relationship_type=RelationshipType.DERIVATIVE,
                tolerance=0.1,
            )
        )

        graph.add_relationship(
            SensorRelationship(
                sensor1="dvl",
                sensor2="ctd",
                field1="altitude",
                field2="depth",
                relationship_type=RelationshipType.COMPLEMENTARY,
                tolerance=5.0,
            )
        )

        # Set default thresholds
        graph.corruption_thresholds = {
            "nan_threshold": 0.01,
            "inf_threshold": 0.001,
            "range_violation_threshold": 0.05,
            "stuck_value_window": 50,
            "stuck_value_threshold": 0.99,
        }

        graph.dropout_thresholds = {
            "gap_multiplier": 3.0,
            "rate_deviation_threshold": 0.5,
            "min_messages_for_stats": 10,
        }

        graph.drift_thresholds = {
            "cusum_threshold": 5.0,
            "window_size": 100,
            "baseline_samples": 1000,
        }

        graph.online_config = {
            "buffer_size": 1000,
            "batch_interval_sec": 1.0,
            "alert_cooldown_sec": 10.0,
            "latency_target_ms": 100,
        }

        return graph

    def _load_sensors(self, sensors_config: dict) -> None:
        """Load sensors from configuration."""
        for sensor_name, sensor_data in sensors_config.items():
            sensor_type = SensorType(sensor_name) if sensor_name in [t.value for t in SensorType] else SensorType.UNKNOWN

            topics = []
            for topic_name in sensor_data.get("topics", []):
                fields = []
                for field_name, field_data in sensor_data.get("fields", {}).items():
                    field_range = tuple(field_data["range"]) if "range" in field_data else None
                    fields.append(
                        FieldSpec(
                            name=field_name,
                            range=field_range,
                            units=field_data.get("units"),
                            is_circular=field_data.get("wrap", False),
                            quality_threshold=field_data.get("quality_threshold"),
                        )
                    )

                topics.append(
                    TopicSpec(
                        name=topic_name,
                        sensor_type=sensor_type,
                        expected_rate_hz=sensor_data.get("expected_rate_hz", 1.0),
                        rate_tolerance=sensor_data.get("rate_tolerance", 0.2),
                        fields=fields,
                    )
                )

            sensor = SensorNode(
                name=sensor_name,
                sensor_type=sensor_type,
                topics=topics,
            )
            self.add_sensor(sensor)

    def _load_relationships(self, relationships_config: list) -> None:
        """Load relationships from configuration."""
        for rel_data in relationships_config:
            rel_type = RelationshipType(rel_data.get("relationship", "complementary"))
            self.add_relationship(
                SensorRelationship(
                    sensor1=rel_data["sensor1"],
                    sensor2=rel_data["sensor2"],
                    field1=rel_data["field1"],
                    field2=rel_data["field2"],
                    relationship_type=rel_type,
                    tolerance=rel_data.get("tolerance", 0.1),
                )
            )

    def _load_thresholds(self, detection_config: dict) -> None:
        """Load detection thresholds from configuration."""
        self.corruption_thresholds = detection_config.get("corruption", {})
        self.dropout_thresholds = detection_config.get("dropout", {})
        self.drift_thresholds = detection_config.get("drift", {})

    def add_sensor(self, sensor: SensorNode) -> None:
        """Add a sensor to the graph."""
        self.sensors[sensor.name] = sensor
        for topic in sensor.topics:
            self._topic_to_sensor[topic.name] = sensor.name

    def add_relationship(self, relationship: SensorRelationship) -> None:
        """Add a relationship between sensors."""
        self.relationships.append(relationship)

    def get_sensor(self, name: str) -> SensorNode | None:
        """Get a sensor by name."""
        return self.sensors.get(name)

    def get_sensor_for_topic(self, topic: str) -> SensorNode | None:
        """Get the sensor that owns a topic."""
        sensor_name = self._topic_to_sensor.get(topic)
        return self.sensors.get(sensor_name) if sensor_name else None

    def get_topic_spec(self, topic: str) -> TopicSpec | None:
        """Get the specification for a topic."""
        sensor = self.get_sensor_for_topic(topic)
        if sensor:
            return sensor.get_topic(topic)
        return None

    def get_all_topics(self) -> list[str]:
        """Get all topic names in the system."""
        return list(self._topic_to_sensor.keys())

    def get_expected_rate(self, topic: str) -> float:
        """Get the expected rate for a topic in Hz."""
        spec = self.get_topic_spec(topic)
        return spec.expected_rate_hz if spec else 1.0

    def get_value_range(self, topic: str, field: str) -> tuple[float, float] | None:
        """Get the expected value range for a field."""
        spec = self.get_topic_spec(topic)
        if spec:
            for field_spec in spec.fields:
                if field_spec.name == field:
                    return field_spec.range
        return None

    def get_related_sensors(self, sensor_name: str) -> list[tuple[str, RelationshipType]]:
        """Get sensors related to the given sensor."""
        related = []
        for rel in self.relationships:
            if rel.sensor1 == sensor_name:
                related.append((rel.sensor2, rel.relationship_type))
            elif rel.sensor2 == sensor_name:
                related.append((rel.sensor1, rel.relationship_type))
        return related

    def validate_topic_rate(self, topic: str, actual_rate: float) -> bool:
        """Check if a topic's actual rate is within acceptable bounds."""
        spec = self.get_topic_spec(topic)
        if spec:
            return spec.min_rate_hz <= actual_rate <= spec.max_rate_hz
        return True  # No spec, assume valid

    def validate_value(self, topic: str, field: str, value: float) -> bool:
        """Check if a value is within expected range."""
        value_range = self.get_value_range(topic, field)
        if value_range:
            return value_range[0] <= value <= value_range[1]
        return True  # No range, assume valid

    def summary(self) -> str:
        """Get a summary of the system graph."""
        lines = [
            "Orpheus System Graph",
            "=" * 40,
            f"Sensors: {len(self.sensors)}",
            f"Topics: {len(self._topic_to_sensor)}",
            f"Relationships: {len(self.relationships)}",
            "",
            "Sensors:",
        ]

        for name, sensor in self.sensors.items():
            lines.append(f"  {name} ({sensor.sensor_type.value})")
            for topic in sensor.topics:
                lines.append(f"    - {topic.name} @ {topic.expected_rate_hz} Hz")

        if self.relationships:
            lines.append("")
            lines.append("Relationships:")
            for rel in self.relationships:
                lines.append(
                    f"  {rel.sensor1}.{rel.field1} <-> {rel.sensor2}.{rel.field2} "
                    f"({rel.relationship_type.value})"
                )

        return "\n".join(lines)
