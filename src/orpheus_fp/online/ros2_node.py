"""ROS 2 node integration for real-time failure prediction.

Provides a ROS 2 node that subscribes to sensor topics and publishes
failure prediction alerts. Requires ROS 2 (rclpy) to be installed.
"""

from __future__ import annotations

import logging
from typing import Any

from ..detection.ensemble import FailurePrediction, AlertLevel
from ..models.system_graph import SystemGraph
from .stream_processor import StreamProcessor

logger = logging.getLogger(__name__)

# Try to import ROS 2 dependencies
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from std_msgs.msg import String
    import json

    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    logger.warning("ROS 2 (rclpy) not available. ROS 2 node functionality disabled.")


def create_failure_prediction_node(
    system_graph: SystemGraph,
    alert_topic: str = "/orpheus/failure_prediction/alerts",
    status_topic: str = "/orpheus/failure_prediction/status",
) -> "FailurePredictionNode":
    """Create and return a failure prediction ROS 2 node.

    Args:
        system_graph: SystemGraph with sensor specifications.
        alert_topic: Topic for publishing alerts.
        status_topic: Topic for publishing status.

    Returns:
        FailurePredictionNode instance.
    """
    if not ROS2_AVAILABLE:
        raise RuntimeError("ROS 2 (rclpy) is not available")

    return FailurePredictionNode(system_graph, alert_topic, status_topic)


if ROS2_AVAILABLE:

    class FailurePredictionNode(Node):
        """ROS 2 node for real-time failure prediction.

        Subscribes to sensor topics defined in the system graph and
        publishes failure prediction alerts.

        Example:
            >>> rclpy.init()
            >>> graph = SystemGraph.default()
            >>> node = FailurePredictionNode(graph)
            >>> rclpy.spin(node)
        """

        def __init__(
            self,
            system_graph: SystemGraph,
            alert_topic: str = "/orpheus/failure_prediction/alerts",
            status_topic: str = "/orpheus/failure_prediction/status",
        ):
            """Initialize the node.

            Args:
                system_graph: SystemGraph with sensor specifications.
                alert_topic: Topic for publishing alerts.
                status_topic: Topic for publishing status.
            """
            super().__init__("failure_prediction_node")

            self.system_graph = system_graph
            self.alert_topic = alert_topic
            self.status_topic = status_topic

            # Initialize stream processor
            online_config = system_graph.online_config
            self.processor = StreamProcessor(
                buffer_size=online_config.get("buffer_size", 1000),
                batch_interval_sec=online_config.get("batch_interval_sec", 1.0),
                alert_cooldown_sec=online_config.get("alert_cooldown_sec", 10.0),
                latency_target_ms=online_config.get("latency_target_ms", 100.0),
                on_alert=self._on_alert,
            )
            self.processor.configure_from_system_graph(system_graph)

            # QoS profile for sensor data
            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )

            # Create subscribers for each topic
            self.subscriptions = []
            for topic in system_graph.get_all_topics():
                # We need to know the message type - using generic approach
                sub = self.create_generic_subscription(topic, sensor_qos)
                if sub:
                    self.subscriptions.append(sub)

            # Publishers for alerts and status
            self.alert_publisher = self.create_publisher(
                String, alert_topic, 10
            )
            self.status_publisher = self.create_publisher(
                String, status_topic, 10
            )

            # Status timer
            self.status_timer = self.create_timer(5.0, self._publish_status)

            self.get_logger().info(
                f"Failure prediction node initialized with {len(self.subscriptions)} subscriptions"
            )

        def create_generic_subscription(self, topic: str, qos: QoSProfile):
            """Create a generic subscription for a topic.

            Note: In a real implementation, you would need to determine
            the message type from the topic or system graph.
            """
            try:
                # This is a simplified example - real implementation would
                # use proper message type discovery
                from sensor_msgs.msg import Imu
                from geometry_msgs.msg import TwistWithCovarianceStamped
                from std_msgs.msg import Float64

                # Map topics to message types based on name patterns
                if "imu" in topic.lower():
                    msg_type = Imu
                elif "velocity" in topic.lower() or "twist" in topic.lower():
                    msg_type = TwistWithCovarianceStamped
                else:
                    msg_type = String  # Fallback

                callback = lambda msg, t=topic: self._on_message(t, msg)
                return self.create_subscription(msg_type, topic, callback, qos)

            except Exception as e:
                self.get_logger().warning(f"Could not create subscription for {topic}: {e}")
                return None

        def _on_message(self, topic: str, msg: Any) -> None:
            """Handle incoming message.

            Args:
                topic: Topic name.
                msg: ROS 2 message.
            """
            # Extract timestamp
            if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
                timestamp = (
                    msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
                )
            else:
                timestamp = self.get_clock().now().nanoseconds / 1e9

            # Convert message to dictionary
            data = self._msg_to_dict(msg)

            # Process through stream processor
            self.processor.process(topic, timestamp, data)

        def _msg_to_dict(self, msg: Any) -> dict[str, Any]:
            """Convert ROS 2 message to dictionary.

            Args:
                msg: ROS 2 message.

            Returns:
                Dictionary representation.
            """
            result = {}

            # Handle common message types
            if hasattr(msg, "__slots__"):
                for slot in msg.__slots__:
                    value = getattr(msg, slot)
                    if hasattr(value, "__slots__"):
                        # Nested message
                        nested = self._msg_to_dict(value)
                        for k, v in nested.items():
                            result[f"{slot}.{k}"] = v
                    elif hasattr(value, "__iter__") and not isinstance(value, str):
                        result[slot] = list(value)
                    else:
                        result[slot] = value

            return result

        def _on_alert(self, prediction: FailurePrediction) -> None:
            """Handle alert from stream processor.

            Args:
                prediction: Failure prediction with alert.
            """
            # Publish alert
            alert_msg = String()
            alert_msg.data = json.dumps(prediction.to_dict())
            self.alert_publisher.publish(alert_msg)

            # Log alert
            level_str = prediction.alert_level.value.upper()
            self.get_logger().warning(
                f"[{level_str}] {prediction.topic}: score={prediction.overall_score:.2f}"
            )

        def _publish_status(self) -> None:
            """Publish status update."""
            status = self.processor.get_current_status()

            # Get latest predictions
            predictions = self.processor.get_latest_predictions()
            summary = self.processor._detector.get_summary(predictions)
            status["prediction_summary"] = summary

            msg = String()
            msg.data = json.dumps(status)
            self.status_publisher.publish(msg)


else:
    # Stub class when ROS 2 is not available
    class FailurePredictionNode:
        """Stub class when ROS 2 is not available."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("ROS 2 (rclpy) is not available")


def main():
    """Main entry point for ROS 2 node."""
    if not ROS2_AVAILABLE:
        print("Error: ROS 2 (rclpy) is not available")
        return

    rclpy.init()

    # Load system graph
    system_graph = SystemGraph.default()

    # Create and spin node
    node = FailurePredictionNode(system_graph)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
