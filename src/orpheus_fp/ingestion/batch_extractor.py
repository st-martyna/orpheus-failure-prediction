"""Batch data extraction from MCAP files to DataFrames and Parquet.

Provides efficient batch extraction of sensor data from MCAP files,
converting ROS 2 messages to pandas DataFrames and optionally saving
to Parquet for fast subsequent analysis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from .mcap_reader import MCAPTopicReader

logger = logging.getLogger(__name__)


@dataclass
class ExtractionConfig:
    """Configuration for batch extraction."""

    # Topics to extract (None = all)
    topics: list[str] | None = None

    # Time range (None = full range)
    start_time: float | None = None
    end_time: float | None = None

    # Chunking for large files
    chunk_duration_sec: float = 300.0  # 5 minutes

    # Output options
    output_dir: Path | None = None
    save_parquet: bool = True
    compression: str = "snappy"

    # Progress bar
    show_progress: bool = True


class BatchExtractor:
    """Extract sensor data from MCAP files to DataFrames.

    Handles large files by processing in chunks and provides
    progress tracking for long extractions.

    Example:
        >>> extractor = BatchExtractor("path/to/file.mcap")
        >>> df = extractor.extract_topic("/orpheus/sensors/imu")
        >>> print(df.head())

        >>> # Extract all topics to parquet
        >>> config = ExtractionConfig(output_dir=Path("./data"))
        >>> extractor.extract_all(config)
    """

    def __init__(self, mcap_path: str | Path):
        """Initialize the batch extractor.

        Args:
            mcap_path: Path to the MCAP file.
        """
        self.reader = MCAPTopicReader(mcap_path)
        self.mcap_path = Path(mcap_path)

    def extract_topic(
        self,
        topic: str,
        start_time: float | None = None,
        end_time: float | None = None,
        max_messages: int | None = None,
    ) -> pd.DataFrame:
        """Extract a single topic to a DataFrame.

        Args:
            topic: Topic name to extract.
            start_time: Start time in seconds.
            end_time: End time in seconds.
            max_messages: Maximum messages to extract.

        Returns:
            DataFrame with timestamp index and message fields as columns.
        """
        arrays = self.reader.read_topic_as_arrays(
            topic=topic,
            start_time=start_time,
            end_time=end_time,
            max_messages=max_messages,
        )

        if not arrays or "timestamp" not in arrays:
            return pd.DataFrame()

        # Create DataFrame
        timestamps = arrays.pop("timestamp")
        df = pd.DataFrame(arrays)
        df["timestamp"] = pd.to_datetime(timestamps, unit="s")
        df = df.set_index("timestamp")

        # Sort by timestamp
        df = df.sort_index()

        return df

    def extract_topics(
        self,
        topics: list[str],
        start_time: float | None = None,
        end_time: float | None = None,
        show_progress: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Extract multiple topics to DataFrames.

        Args:
            topics: List of topic names.
            start_time: Start time in seconds.
            end_time: End time in seconds.
            show_progress: Show progress bar.

        Returns:
            Dictionary mapping topic names to DataFrames.
        """
        results = {}
        iterator = tqdm(topics, desc="Extracting topics") if show_progress else topics

        for topic in iterator:
            try:
                df = self.extract_topic(topic, start_time, end_time)
                if not df.empty:
                    results[topic] = df
                    logger.info(f"Extracted {len(df)} messages from {topic}")
            except Exception as e:
                logger.error(f"Failed to extract {topic}: {e}")

        return results

    def extract_all(self, config: ExtractionConfig | None = None) -> dict[str, pd.DataFrame]:
        """Extract all topics (or configured subset) from the MCAP file.

        Args:
            config: Extraction configuration. Uses defaults if None.

        Returns:
            Dictionary mapping topic names to DataFrames.
        """
        config = config or ExtractionConfig()

        # Determine topics to extract
        topics = config.topics or self.reader.topics

        # Extract topics
        results = self.extract_topics(
            topics=topics,
            start_time=config.start_time,
            end_time=config.end_time,
            show_progress=config.show_progress,
        )

        # Save to parquet if configured
        if config.save_parquet and config.output_dir:
            self.save_to_parquet(results, config.output_dir, config.compression)

        return results

    def extract_chunked(
        self,
        topic: str,
        chunk_duration_sec: float = 300.0,
        callback: callable | None = None,
    ) -> pd.DataFrame:
        """Extract a topic in time-based chunks for memory efficiency.

        Args:
            topic: Topic to extract.
            chunk_duration_sec: Duration of each chunk in seconds.
            callback: Optional callback(chunk_df, chunk_start, chunk_end) for each chunk.

        Returns:
            Complete DataFrame (or empty if using callback only).
        """
        start = self.reader.start_time
        end = self.reader.end_time

        if start is None or end is None:
            return self.extract_topic(topic)

        chunks = []
        current = start
        total_chunks = int(np.ceil((end - start) / chunk_duration_sec))

        with tqdm(total=total_chunks, desc=f"Extracting {topic}") as pbar:
            while current < end:
                chunk_end = min(current + chunk_duration_sec, end)
                chunk_df = self.extract_topic(topic, start_time=current, end_time=chunk_end)

                if callback:
                    callback(chunk_df, current, chunk_end)
                else:
                    chunks.append(chunk_df)

                current = chunk_end
                pbar.update(1)

        if chunks:
            return pd.concat(chunks, axis=0)
        return pd.DataFrame()

    def save_to_parquet(
        self,
        data: dict[str, pd.DataFrame],
        output_dir: Path,
        compression: str = "snappy",
    ) -> dict[str, Path]:
        """Save extracted DataFrames to Parquet files.

        Args:
            data: Dictionary mapping topic names to DataFrames.
            output_dir: Output directory.
            compression: Parquet compression (snappy, gzip, etc.).

        Returns:
            Dictionary mapping topic names to output file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {}
        for topic, df in data.items():
            # Create safe filename from topic
            safe_name = topic.replace("/", "_").strip("_")
            output_path = output_dir / f"{safe_name}.parquet"

            df.to_parquet(output_path, compression=compression)
            paths[topic] = output_path
            logger.info(f"Saved {topic} to {output_path}")

        return paths

    @staticmethod
    def load_from_parquet(parquet_path: Path) -> pd.DataFrame:
        """Load a DataFrame from a Parquet file.

        Args:
            parquet_path: Path to Parquet file.

        Returns:
            DataFrame with timestamp index.
        """
        return pd.read_parquet(parquet_path)

    def get_extraction_summary(self) -> dict[str, Any]:
        """Get summary information about what will be extracted.

        Returns:
            Dictionary with file and topic information.
        """
        return {
            "file": str(self.mcap_path),
            "file_size_mb": self.mcap_path.stat().st_size / (1024 * 1024),
            "duration_sec": self.reader.duration,
            "topics": len(self.reader.topics),
            "topic_list": self.reader.topics,
            "start_time": self.reader.start_time,
            "end_time": self.reader.end_time,
        }


class MultiFileExtractor:
    """Extract data from multiple MCAP files.

    Handles directories containing multiple MCAP files (e.g., split bags)
    and concatenates data across files.
    """

    def __init__(self, paths: list[Path]):
        """Initialize with multiple file paths.

        Args:
            paths: List of MCAP file paths.
        """
        self.paths = sorted(paths)
        self.extractors = [BatchExtractor(p) for p in self.paths]

    @classmethod
    def from_directory(cls, directory: Path) -> "MultiFileExtractor":
        """Create extractor from all MCAP files in a directory.

        Args:
            directory: Directory containing MCAP files.

        Returns:
            MultiFileExtractor instance.
        """
        from .mcap_reader import discover_mcap_files

        paths = discover_mcap_files(directory)
        if not paths:
            raise ValueError(f"No MCAP files found in {directory}")
        return cls(paths)

    def extract_topic(self, topic: str, show_progress: bool = True) -> pd.DataFrame:
        """Extract a topic from all files and concatenate.

        Args:
            topic: Topic name.
            show_progress: Show progress bar.

        Returns:
            Concatenated DataFrame from all files.
        """
        dfs = []
        iterator = tqdm(self.extractors, desc="Files") if show_progress else self.extractors

        for extractor in iterator:
            try:
                df = extractor.extract_topic(topic)
                if not df.empty:
                    dfs.append(df)
            except Exception as e:
                logger.error(f"Failed to extract from {extractor.mcap_path}: {e}")

        if not dfs:
            return pd.DataFrame()

        return pd.concat(dfs, axis=0).sort_index()

    def get_total_duration(self) -> float:
        """Get total duration across all files in seconds."""
        return sum(e.reader.duration or 0 for e in self.extractors)

    def get_total_messages(self, topic: str) -> int:
        """Get total message count for a topic across all files."""
        total = 0
        for extractor in self.extractors:
            info = extractor.reader.get_topic_info(topic)
            if info:
                total += info.message_count
        return total
