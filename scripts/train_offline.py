#!/usr/bin/env python3
"""Offline training script for failure prediction models.

Processes MCAP files, extracts features, and trains/evaluates
the anomaly detection models.

Usage:
    python scripts/train_offline.py --mcap-path /path/to/file.mcap
    python scripts/train_offline.py --mcap-dir /path/to/mcap/dir --output ./models
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orpheus_fp.ingestion.mcap_reader import MCAPTopicReader, discover_mcap_files
from orpheus_fp.ingestion.batch_extractor import BatchExtractor, ExtractionConfig
from orpheus_fp.models.system_graph import SystemGraph
from orpheus_fp.features.timing_features import TimingFeatureExtractor
from orpheus_fp.features.value_features import ValueFeatureExtractor
from orpheus_fp.detection.ensemble import EnsembleDetector
from orpheus_fp.detection.corruption_detector import CorruptionDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train offline failure prediction models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--mcap-path",
        type=Path,
        help="Path to single MCAP file",
    )
    parser.add_argument(
        "--mcap-dir",
        type=Path,
        help="Directory containing MCAP files",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "sensor_specs.yaml",
        help="Path to sensor specs config",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./output"),
        help="Output directory for results",
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        help="Specific topics to process (default: all)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Maximum duration in seconds to process",
    )
    parser.add_argument(
        "--extract-parquet",
        action="store_true",
        help="Extract data to parquet files",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )

    return parser.parse_args()


def load_mcap_files(args: argparse.Namespace) -> list[Path]:
    """Load MCAP file paths from arguments."""
    if args.mcap_path:
        if not args.mcap_path.exists():
            raise FileNotFoundError(f"MCAP file not found: {args.mcap_path}")
        return [args.mcap_path]

    if args.mcap_dir:
        files = discover_mcap_files(args.mcap_dir)
        if not files:
            raise ValueError(f"No MCAP files found in {args.mcap_dir}")
        return files

    raise ValueError("Must specify either --mcap-path or --mcap-dir")


def extract_features(
    reader: MCAPTopicReader,
    system_graph: SystemGraph,
    topics: list[str] | None = None,
    max_duration: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Extract features from MCAP file.

    Args:
        reader: MCAP reader instance.
        system_graph: System graph with sensor specs.
        topics: Specific topics to process.
        max_duration: Maximum duration in seconds.

    Returns:
        Dictionary of topic -> feature DataFrame.
    """
    topics = topics or reader.topics
    logger.info(f"Extracting features from {len(topics)} topics")

    # Compute end time if max duration specified
    start_time = reader.start_time
    end_time = None
    if max_duration and start_time:
        end_time = start_time + max_duration

    results = {}

    for topic in tqdm(topics, desc="Extracting features"):
        topic_spec = system_graph.get_topic_spec(topic)
        expected_rate = topic_spec.expected_rate_hz if topic_spec else 1.0

        try:
            # Read timestamps
            timestamps = reader.get_topic_timestamps(
                topic, start_time=start_time, end_time=end_time
            )

            if len(timestamps) < 10:
                logger.warning(f"Insufficient data for {topic}: {len(timestamps)} messages")
                continue

            # Extract timing features
            timing_extractor = TimingFeatureExtractor(expected_rate_hz=expected_rate)
            timing_features = timing_extractor.extract_windowed(
                timestamps, window_sec=60.0, step_sec=30.0
            )

            # Read values for value features
            arrays = reader.read_topic_as_arrays(
                topic, start_time=start_time, end_time=end_time, max_messages=100000
            )

            if "timestamp" in arrays:
                value_features_list = []
                value_extractor = ValueFeatureExtractor()

                for field, values in arrays.items():
                    if field == "timestamp":
                        continue
                    if not np.issubdtype(values.dtype, np.number):
                        continue

                    features = value_extractor.extract(values)
                    feat_dict = features.to_dict()
                    feat_dict["field"] = field
                    value_features_list.append(feat_dict)

                if value_features_list:
                    value_features = pd.DataFrame(value_features_list)
                    value_features["topic"] = topic
                    results[topic] = {
                        "timing": timing_features,
                        "values": value_features,
                    }

        except Exception as e:
            logger.error(f"Failed to extract features from {topic}: {e}")

    return results


def train_detector(
    features: dict[str, Any],
    system_graph: SystemGraph,
) -> EnsembleDetector:
    """Train the ensemble detector.

    Args:
        features: Extracted features.
        system_graph: System graph with specs.

    Returns:
        Trained EnsembleDetector.
    """
    logger.info("Training ensemble detector")

    detector = EnsembleDetector()
    detector.configure_from_system_graph(system_graph)

    # The ensemble detector is mostly rule-based, so "training" is mainly
    # about establishing baselines for CUSUM and other detectors

    return detector


def evaluate_detector(
    detector: EnsembleDetector,
    reader: MCAPTopicReader,
    system_graph: SystemGraph,
    topics: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate detector on data.

    Args:
        detector: Trained detector.
        reader: MCAP reader.
        system_graph: System graph.
        topics: Topics to evaluate.

    Returns:
        Evaluation results.
    """
    logger.info("Evaluating detector")

    topics = topics or reader.topics
    extractor = BatchExtractor(reader.mcap_path)

    results = {
        "topics": {},
        "summary": {
            "total_topics": len(topics),
            "topics_with_alerts": 0,
            "total_alerts": 0,
        },
    }

    for topic in tqdm(topics, desc="Evaluating"):
        try:
            df = extractor.extract_topic(topic, max_messages=10000)

            if df.empty:
                continue

            timestamps = df.index.values
            prediction = detector.predict(df, timestamps, topic)

            results["topics"][topic] = {
                "overall_score": prediction.overall_score,
                "alert_level": prediction.alert_level.value,
                "corruption_score": prediction.corruption_score,
                "dropout_score": prediction.dropout_score,
                "drift_score": prediction.drift_score,
                "total_alerts": prediction.total_alert_count,
            }

            if prediction.has_alerts:
                results["summary"]["topics_with_alerts"] += 1
                results["summary"]["total_alerts"] += prediction.total_alert_count

        except Exception as e:
            logger.error(f"Evaluation failed for {topic}: {e}")

    return results


def save_results(
    results: dict[str, Any],
    output_dir: Path,
) -> None:
    """Save results to output directory.

    Args:
        results: Results dictionary.
        output_dir: Output directory.
    """
    import json

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save evaluation results
    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {output_dir}")


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Load system graph
    if args.config.exists():
        logger.info(f"Loading config from {args.config}")
        system_graph = SystemGraph.from_config(args.config)
    else:
        logger.info("Using default system graph")
        system_graph = SystemGraph.default()

    # Load MCAP files
    try:
        mcap_files = load_mcap_files(args)
        logger.info(f"Found {len(mcap_files)} MCAP file(s)")
    except Exception as e:
        logger.error(f"Failed to load MCAP files: {e}")
        return 1

    # Process each file
    all_features = {}

    for mcap_path in mcap_files:
        logger.info(f"Processing {mcap_path}")

        reader = MCAPTopicReader(mcap_path)
        logger.info(f"\n{reader.get_topic_summary()}")

        # Extract data to parquet if requested
        if args.extract_parquet:
            extractor = BatchExtractor(mcap_path)
            config = ExtractionConfig(
                topics=args.topics,
                end_time=reader.start_time + args.max_duration if args.max_duration else None,
                output_dir=args.output / "parquet",
                save_parquet=True,
            )
            extractor.extract_all(config)

        # Extract features
        features = extract_features(
            reader,
            system_graph,
            topics=args.topics,
            max_duration=args.max_duration,
        )
        all_features.update(features)

        # Train detector
        detector = train_detector(features, system_graph)

        # Evaluate
        eval_results = evaluate_detector(
            detector,
            reader,
            system_graph,
            topics=args.topics,
        )

        # Save results
        save_results(eval_results, args.output)

        # Print summary
        logger.info("\n" + "=" * 50)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Topics analyzed: {eval_results['summary']['total_topics']}")
        logger.info(f"Topics with alerts: {eval_results['summary']['topics_with_alerts']}")
        logger.info(f"Total alerts: {eval_results['summary']['total_alerts']}")

        # Show top issues
        topic_scores = [
            (t, r["overall_score"]) for t, r in eval_results["topics"].items()
        ]
        topic_scores.sort(key=lambda x: x[1], reverse=True)

        logger.info("\nTop issues:")
        for topic, score in topic_scores[:5]:
            level = eval_results["topics"][topic]["alert_level"]
            logger.info(f"  {topic}: {score:.3f} ({level})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
