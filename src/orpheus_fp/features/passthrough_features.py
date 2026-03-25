"""Passthrough message feature extraction.

Specialized features for request/response pattern analysis in
passthrough topics (ALT, CTD via serial passthrough).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PassthroughFeatures:
    """Container for passthrough message features."""

    # Response rate
    request_count: int
    response_count: int
    response_rate: float  # Responses per request

    # Latency
    latency_mean_ms: float
    latency_std_ms: float
    latency_max_ms: float
    latency_timeout_ratio: float  # Responses > timeout

    # Parse success
    parse_success_ratio: float
    parse_failure_count: int

    # Message integrity
    checksum_failure_ratio: float
    malformed_message_ratio: float

    # Pattern consistency
    sequence_gap_count: int
    out_of_order_ratio: float

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return {
            "passthrough_request_count": self.request_count,
            "passthrough_response_count": self.response_count,
            "passthrough_response_rate": self.response_rate,
            "passthrough_latency_mean_ms": self.latency_mean_ms,
            "passthrough_latency_std_ms": self.latency_std_ms,
            "passthrough_latency_max_ms": self.latency_max_ms,
            "passthrough_latency_timeout_ratio": self.latency_timeout_ratio,
            "passthrough_parse_success_ratio": self.parse_success_ratio,
            "passthrough_parse_failure_count": self.parse_failure_count,
            "passthrough_checksum_failure_ratio": self.checksum_failure_ratio,
            "passthrough_malformed_message_ratio": self.malformed_message_ratio,
            "passthrough_sequence_gap_count": self.sequence_gap_count,
            "passthrough_out_of_order_ratio": self.out_of_order_ratio,
        }

    def to_array(self) -> np.ndarray:
        """Convert to feature array."""
        return np.array(list(self.to_dict().values()))


class PassthroughFeatureExtractor:
    """Extract features from passthrough messages.

    Passthrough topics contain raw serial data that is forwarded
    through ROS. This extractor analyzes request/response patterns,
    latency, and message integrity.

    Example:
        >>> extractor = PassthroughFeatureExtractor()
        >>> features = extractor.extract(passthrough_df)
    """

    def __init__(
        self,
        timeout_ms: float = 1000.0,
        expected_response_rate: float = 0.95,
    ):
        """Initialize the extractor.

        Args:
            timeout_ms: Response latency above this is a timeout.
            expected_response_rate: Expected ratio of responses to requests.
        """
        self.timeout_ms = timeout_ms
        self.expected_response_rate = expected_response_rate

    def extract(
        self,
        df: pd.DataFrame,
        request_col: str | None = None,
        response_col: str | None = None,
    ) -> PassthroughFeatures:
        """Extract passthrough features.

        Args:
            df: DataFrame with passthrough data.
            request_col: Column containing request data.
            response_col: Column containing response data.

        Returns:
            PassthroughFeatures dataclass.
        """
        if df is None or df.empty:
            return self._empty_features()

        # Detect request/response columns if not specified
        if request_col is None:
            request_col = self._find_request_column(df)
        if response_col is None:
            response_col = self._find_response_column(df)

        # Extract response rate
        rate_features = self._extract_rate_features(df, request_col, response_col)

        # Extract latency features
        latency_features = self._extract_latency_features(df)

        # Extract parse features
        parse_features = self._extract_parse_features(df)

        # Extract sequence features
        sequence_features = self._extract_sequence_features(df)

        return PassthroughFeatures(
            request_count=rate_features["request_count"],
            response_count=rate_features["response_count"],
            response_rate=rate_features["response_rate"],
            latency_mean_ms=latency_features["mean_ms"],
            latency_std_ms=latency_features["std_ms"],
            latency_max_ms=latency_features["max_ms"],
            latency_timeout_ratio=latency_features["timeout_ratio"],
            parse_success_ratio=parse_features["success_ratio"],
            parse_failure_count=parse_features["failure_count"],
            checksum_failure_ratio=parse_features["checksum_failure_ratio"],
            malformed_message_ratio=parse_features["malformed_ratio"],
            sequence_gap_count=sequence_features["gap_count"],
            out_of_order_ratio=sequence_features["out_of_order_ratio"],
        )

    def _extract_rate_features(
        self,
        df: pd.DataFrame,
        request_col: str | None,
        response_col: str | None,
    ) -> dict[str, Any]:
        """Extract request/response rate features."""
        request_count = len(df)
        response_count = len(df)  # Assuming each row is a response

        # If we have explicit request/response columns
        if request_col and request_col in df.columns:
            request_count = df[request_col].notna().sum()
        if response_col and response_col in df.columns:
            response_count = df[response_col].notna().sum()

        response_rate = response_count / request_count if request_count > 0 else 0.0

        return {
            "request_count": request_count,
            "response_count": response_count,
            "response_rate": response_rate,
        }

    def _extract_latency_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract latency features."""
        # Look for latency column or compute from timestamps
        latency_col = self._find_latency_column(df)

        if latency_col and latency_col in df.columns:
            latencies = df[latency_col].values * 1000  # Convert to ms
        elif hasattr(df.index, "to_series"):
            # Estimate latency from inter-message times
            timestamps = df.index.to_series()
            if len(timestamps) > 1:
                intervals = timestamps.diff().dt.total_seconds() * 1000
                latencies = intervals.values[1:]  # Skip first NaN
            else:
                latencies = np.array([])
        else:
            latencies = np.array([])

        valid_latencies = latencies[np.isfinite(latencies)]

        if len(valid_latencies) == 0:
            return {
                "mean_ms": np.nan,
                "std_ms": np.nan,
                "max_ms": np.nan,
                "timeout_ratio": 0.0,
            }

        return {
            "mean_ms": np.mean(valid_latencies),
            "std_ms": np.std(valid_latencies),
            "max_ms": np.max(valid_latencies),
            "timeout_ratio": np.mean(valid_latencies > self.timeout_ms),
        }

    def _extract_parse_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract parsing success features."""
        # Look for parse status column
        parse_col = self._find_parse_column(df)

        if parse_col and parse_col in df.columns:
            parse_status = df[parse_col].values
            success_mask = parse_status == True  # noqa: E712
            failure_count = int(np.sum(~success_mask))
            success_ratio = np.mean(success_mask)
        else:
            # Estimate from data validity
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                nan_ratio = df[numeric_cols].isna().mean().mean()
                success_ratio = 1.0 - nan_ratio
                failure_count = int(df[numeric_cols].isna().any(axis=1).sum())
            else:
                success_ratio = 1.0
                failure_count = 0

        # Look for checksum column
        checksum_col = self._find_checksum_column(df)
        if checksum_col and checksum_col in df.columns:
            checksum_failure_ratio = float(df[checksum_col].mean())
        else:
            checksum_failure_ratio = 0.0

        # Estimate malformed messages
        malformed_ratio = 1.0 - success_ratio

        return {
            "success_ratio": success_ratio,
            "failure_count": failure_count,
            "checksum_failure_ratio": checksum_failure_ratio,
            "malformed_ratio": malformed_ratio,
        }

    def _extract_sequence_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract sequence/ordering features."""
        # Look for sequence number column
        seq_col = self._find_sequence_column(df)

        if seq_col and seq_col in df.columns:
            sequences = df[seq_col].values
            valid_seq = sequences[np.isfinite(sequences)]

            if len(valid_seq) > 1:
                # Count gaps (missing sequence numbers)
                diffs = np.diff(valid_seq)
                gap_count = int(np.sum(diffs > 1))

                # Count out-of-order
                out_of_order = np.sum(diffs < 0)
                out_of_order_ratio = out_of_order / len(diffs)
            else:
                gap_count = 0
                out_of_order_ratio = 0.0
        else:
            gap_count = 0
            out_of_order_ratio = 0.0

        return {
            "gap_count": gap_count,
            "out_of_order_ratio": out_of_order_ratio,
        }

    def _find_request_column(self, df: pd.DataFrame) -> str | None:
        """Find request column."""
        for col in ["request", "req", "command", "cmd"]:
            if col in df.columns:
                return col
        return None

    def _find_response_column(self, df: pd.DataFrame) -> str | None:
        """Find response column."""
        for col in ["response", "resp", "data", "payload"]:
            if col in df.columns:
                return col
        return None

    def _find_latency_column(self, df: pd.DataFrame) -> str | None:
        """Find latency column."""
        for col in ["latency", "response_time", "rtt"]:
            if col in df.columns:
                return col
        return None

    def _find_parse_column(self, df: pd.DataFrame) -> str | None:
        """Find parse status column."""
        for col in ["parsed", "parse_success", "valid"]:
            if col in df.columns:
                return col
        return None

    def _find_checksum_column(self, df: pd.DataFrame) -> str | None:
        """Find checksum column."""
        for col in ["checksum_fail", "checksum_error", "crc_error"]:
            if col in df.columns:
                return col
        return None

    def _find_sequence_column(self, df: pd.DataFrame) -> str | None:
        """Find sequence number column."""
        for col in ["sequence", "seq", "seq_num", "msg_id"]:
            if col in df.columns:
                return col
        return None

    def _empty_features(self) -> PassthroughFeatures:
        """Return empty features."""
        return PassthroughFeatures(
            request_count=0,
            response_count=0,
            response_rate=0.0,
            latency_mean_ms=np.nan,
            latency_std_ms=np.nan,
            latency_max_ms=np.nan,
            latency_timeout_ratio=0.0,
            parse_success_ratio=0.0,
            parse_failure_count=0,
            checksum_failure_ratio=0.0,
            malformed_message_ratio=0.0,
            sequence_gap_count=0,
            out_of_order_ratio=0.0,
        )


def analyze_serial_health(df: pd.DataFrame) -> dict[str, bool]:
    """Quick serial/passthrough health check.

    Returns:
        Dictionary of health indicators.
    """
    extractor = PassthroughFeatureExtractor()
    features = extractor.extract(df)

    return {
        "response_rate_ok": features.response_rate >= 0.9,
        "latency_ok": features.latency_mean_ms < 500,
        "no_timeouts": features.latency_timeout_ratio < 0.1,
        "parsing_ok": features.parse_success_ratio >= 0.95,
        "no_sequence_gaps": features.sequence_gap_count < 10,
    }
