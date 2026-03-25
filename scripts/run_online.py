#!/usr/bin/env python3
"""Online processing script for failure prediction.

Runs the real-time failure prediction system, either by:
- Replaying data from MCAP files
- Connecting to live ROS 2 topics (requires ROS 2)
- Running the monitoring dashboard

Usage:
    # Replay mode
    python scripts/run_online.py replay --mcap-path /path/to/file.mcap

    # Dashboard mode (with demo data)
    python scripts/run_online.py dashboard

    # ROS 2 node mode (requires ROS 2)
    python scripts/run_online.py ros2
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run online failure prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="mode", help="Operating mode")

    # Replay mode
    replay_parser = subparsers.add_parser("replay", help="Replay MCAP file")
    replay_parser.add_argument(
        "--mcap-path",
        type=Path,
        required=True,
        help="Path to MCAP file",
    )
    replay_parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Replay speed multiplier (default: 1.0 = realtime)",
    )
    replay_parser.add_argument(
        "--topics",
        nargs="+",
        help="Specific topics to process",
    )
    replay_parser.add_argument(
        "--start-offset",
        type=float,
        default=0.0,
        help="Start offset in seconds",
    )
    replay_parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration to replay in seconds",
    )

    # Dashboard mode
    dash_parser = subparsers.add_parser("dashboard", help="Run dashboard")
    dash_parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Dashboard port",
    )
    dash_parser.add_argument(
        "--mcap-path",
        type=Path,
        help="Optional MCAP file to load",
    )
    dash_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )

    # ROS 2 mode
    ros2_parser = subparsers.add_parser("ros2", help="Run as ROS 2 node")
    ros2_parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "sensor_specs.yaml",
        help="Path to sensor specs config",
    )

    # Common arguments
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "sensor_specs.yaml",
        help="Path to sensor specs config",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )

    return parser.parse_args()


def run_replay(args: argparse.Namespace) -> int:
    """Run replay mode."""
    from orpheus_fp.ingestion.mcap_reader import MCAPTopicReader
    from orpheus_fp.ingestion.batch_extractor import BatchExtractor
    from orpheus_fp.models.system_graph import SystemGraph
    from orpheus_fp.online.stream_processor import StreamProcessor, BatchReplayProcessor
    from orpheus_fp.detection.ensemble import AlertLevel

    logger.info(f"Loading MCAP file: {args.mcap_path}")
    reader = MCAPTopicReader(args.mcap_path)
    logger.info(reader.get_topic_summary())

    # Load system graph
    if hasattr(args, 'config') and args.config.exists():
        system_graph = SystemGraph.from_config(args.config)
    else:
        system_graph = SystemGraph.default()

    # Create stream processor
    def on_alert(prediction):
        level = prediction.alert_level.value.upper()
        logger.warning(
            f"[{level}] {prediction.topic}: "
            f"score={prediction.overall_score:.3f} "
            f"(corruption={prediction.corruption_score:.2f}, "
            f"dropout={prediction.dropout_score:.2f}, "
            f"drift={prediction.drift_score:.2f})"
        )

    processor = StreamProcessor(
        buffer_size=1000,
        batch_interval_sec=1.0,
        alert_cooldown_sec=5.0,
        on_alert=on_alert,
    )
    processor.configure_from_system_graph(system_graph)

    # Extract data
    logger.info("Extracting data from MCAP file...")
    extractor = BatchExtractor(args.mcap_path)

    topics = args.topics or reader.topics
    start_time = reader.start_time + args.start_offset if reader.start_time else None
    end_time = None
    if args.duration and start_time:
        end_time = start_time + args.duration

    data = extractor.extract_topics(
        topics,
        start_time=start_time,
        end_time=end_time,
    )

    logger.info(f"Extracted {len(data)} topics")

    # Create replay processor
    replay = BatchReplayProcessor(processor, speed_multiplier=args.speed)

    # Run replay
    logger.info(f"Starting replay at {args.speed}x speed...")
    realtime = args.speed <= 10.0  # Only do realtime delays for reasonable speeds

    predictions = replay.replay_from_dataframes(data, realtime=realtime)

    # Summary
    logger.info("\n" + "=" * 50)
    logger.info("REPLAY SUMMARY")
    logger.info("=" * 50)

    status = processor.get_current_status()
    logger.info(f"Messages processed: {status['summary']['total_messages']}")
    logger.info(f"Predictions made: {status['summary']['total_predictions']}")
    logger.info(f"Alerts generated: {status['summary']['total_alerts']}")

    if "latency_mean_ms" in status["summary"]:
        logger.info(f"Mean latency: {status['summary']['latency_mean_ms']:.2f} ms")

    # Show alert breakdown
    critical = sum(1 for p in predictions if p.alert_level == AlertLevel.CRITICAL)
    warning = sum(1 for p in predictions if p.alert_level == AlertLevel.WARNING)

    logger.info(f"\nAlerts: {critical} critical, {warning} warning")

    return 0


def run_dashboard(args: argparse.Namespace) -> int:
    """Run dashboard mode."""
    from orpheus_fp.visualization.dashboard import create_dashboard
    from orpheus_fp.models.system_graph import SystemGraph
    from orpheus_fp.online.stream_processor import StreamProcessor

    logger.info("Starting dashboard...")

    # Load system graph
    if hasattr(args, 'config') and args.config and args.config.exists():
        system_graph = SystemGraph.from_config(args.config)
    else:
        system_graph = SystemGraph.default()

    # Create processor if MCAP file provided
    processor = None
    if hasattr(args, 'mcap_path') and args.mcap_path:
        from orpheus_fp.ingestion.batch_extractor import BatchExtractor
        from orpheus_fp.online.stream_processor import BatchReplayProcessor

        processor = StreamProcessor()
        processor.configure_from_system_graph(system_graph)

        # Load data
        extractor = BatchExtractor(args.mcap_path)
        data = extractor.extract_topics(extractor.reader.topics[:5])  # First 5 topics

        # Process data
        replay = BatchReplayProcessor(processor, speed_multiplier=100.0)
        replay.replay_from_dataframes(data, realtime=False)

    # Create and run dashboard
    app = create_dashboard(
        processor=processor,
        system_graph=system_graph,
        port=args.port,
        debug=args.debug,
    )

    logger.info(f"Dashboard running at http://localhost:{args.port}")
    app.run(debug=args.debug, port=args.port)

    return 0


def run_ros2(args: argparse.Namespace) -> int:
    """Run ROS 2 node mode."""
    try:
        from orpheus_fp.online.ros2_node import main as ros2_main
        ros2_main()
        return 0
    except RuntimeError as e:
        logger.error(f"ROS 2 not available: {e}")
        logger.info("Install ROS 2 and rclpy to use this mode")
        return 1


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.mode == "replay":
        return run_replay(args)
    elif args.mode == "dashboard":
        return run_dashboard(args)
    elif args.mode == "ros2":
        return run_ros2(args)
    else:
        # Default to dashboard with demo data
        logger.info("No mode specified, starting dashboard with demo data")
        args.mode = "dashboard"
        args.port = 8050
        args.debug = False
        args.mcap_path = None
        return run_dashboard(args)


if __name__ == "__main__":
    sys.exit(main())
