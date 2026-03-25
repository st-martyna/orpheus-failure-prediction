"""DVL-specific feature extraction.

Specialized features for Doppler Velocity Log data including
Figure of Merit analysis, velocity spike detection, and
altitude-depth correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DVLFeatures:
    """Container for DVL-specific features."""

    # Velocity features
    velocity_magnitude_mean: float
    velocity_magnitude_std: float
    velocity_magnitude_max: float
    velocity_spike_ratio: float  # Sudden velocity jumps

    # Figure of Merit (quality)
    fom_mean: float
    fom_std: float
    fom_min: float
    fom_below_threshold_ratio: float
    fom_degradation_trend: float  # Slope of FoM over time

    # Altitude features
    altitude_mean: float
    altitude_std: float
    altitude_invalid_ratio: float  # Out of range or NaN

    # Beam validity
    beam_failure_ratio: float  # Beams with invalid readings

    # Consistency
    altitude_depth_correlation: float
    velocity_acceleration_consistency: float

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return {
            "dvl_velocity_magnitude_mean": self.velocity_magnitude_mean,
            "dvl_velocity_magnitude_std": self.velocity_magnitude_std,
            "dvl_velocity_magnitude_max": self.velocity_magnitude_max,
            "dvl_velocity_spike_ratio": self.velocity_spike_ratio,
            "dvl_fom_mean": self.fom_mean,
            "dvl_fom_std": self.fom_std,
            "dvl_fom_min": self.fom_min,
            "dvl_fom_below_threshold_ratio": self.fom_below_threshold_ratio,
            "dvl_fom_degradation_trend": self.fom_degradation_trend,
            "dvl_altitude_mean": self.altitude_mean,
            "dvl_altitude_std": self.altitude_std,
            "dvl_altitude_invalid_ratio": self.altitude_invalid_ratio,
            "dvl_beam_failure_ratio": self.beam_failure_ratio,
            "dvl_altitude_depth_correlation": self.altitude_depth_correlation,
            "dvl_velocity_acceleration_consistency": self.velocity_acceleration_consistency,
        }

    def to_array(self) -> np.ndarray:
        """Convert to feature array."""
        return np.array(list(self.to_dict().values()))


class DVLFeatureExtractor:
    """Extract DVL-specific features.

    Example:
        >>> extractor = DVLFeatureExtractor()
        >>> features = extractor.extract(velocity_df, altitude_df, fom_df, ctd_df)
    """

    def __init__(
        self,
        velocity_range: tuple[float, float] = (-10, 10),
        altitude_range: tuple[float, float] = (0, 200),
        fom_threshold: float = 0.8,
        spike_threshold: float = 2.0,
    ):
        """Initialize the extractor.

        Args:
            velocity_range: Valid velocity range (m/s).
            altitude_range: Valid altitude range (m).
            fom_threshold: FoM below this is poor quality.
            spike_threshold: Velocity change > this * std is a spike.
        """
        self.velocity_range = velocity_range
        self.altitude_range = altitude_range
        self.fom_threshold = fom_threshold
        self.spike_threshold = spike_threshold

    def extract(
        self,
        velocity_df: pd.DataFrame | None = None,
        altitude_df: pd.DataFrame | None = None,
        fom_df: pd.DataFrame | None = None,
        ctd_df: pd.DataFrame | None = None,
        imu_df: pd.DataFrame | None = None,
    ) -> DVLFeatures:
        """Extract DVL features.

        Args:
            velocity_df: DataFrame with velocity data (vx, vy, vz).
            altitude_df: DataFrame with altitude data.
            fom_df: DataFrame with Figure of Merit data.
            ctd_df: Optional CTD DataFrame for altitude-depth correlation.
            imu_df: Optional IMU DataFrame for velocity-acceleration consistency.

        Returns:
            DVLFeatures dataclass.
        """
        # Velocity features
        vel_features = self._extract_velocity_features(velocity_df)

        # FoM features
        fom_features = self._extract_fom_features(fom_df)

        # Altitude features
        alt_features = self._extract_altitude_features(altitude_df)

        # Beam validity
        beam_failure = self._estimate_beam_failure(velocity_df, fom_df)

        # Cross-sensor consistency
        alt_depth_corr = self._compute_altitude_depth_correlation(altitude_df, ctd_df)
        vel_acc_consistency = self._compute_velocity_acceleration_consistency(
            velocity_df, imu_df
        )

        return DVLFeatures(
            velocity_magnitude_mean=vel_features["magnitude_mean"],
            velocity_magnitude_std=vel_features["magnitude_std"],
            velocity_magnitude_max=vel_features["magnitude_max"],
            velocity_spike_ratio=vel_features["spike_ratio"],
            fom_mean=fom_features["mean"],
            fom_std=fom_features["std"],
            fom_min=fom_features["min"],
            fom_below_threshold_ratio=fom_features["below_threshold_ratio"],
            fom_degradation_trend=fom_features["degradation_trend"],
            altitude_mean=alt_features["mean"],
            altitude_std=alt_features["std"],
            altitude_invalid_ratio=alt_features["invalid_ratio"],
            beam_failure_ratio=beam_failure,
            altitude_depth_correlation=alt_depth_corr,
            velocity_acceleration_consistency=vel_acc_consistency,
        )

    def _extract_velocity_features(self, df: pd.DataFrame | None) -> dict[str, float]:
        """Extract velocity features."""
        default = {
            "magnitude_mean": np.nan,
            "magnitude_std": np.nan,
            "magnitude_max": np.nan,
            "spike_ratio": 0.0,
        }

        if df is None or df.empty:
            return default

        # Find velocity columns
        vel_cols = self._find_velocity_columns(df)
        if vel_cols is None:
            return default

        vx, vy, vz = [df[c].values for c in vel_cols]

        # Compute magnitude
        magnitude = np.sqrt(vx**2 + vy**2 + vz**2)
        valid_mag = magnitude[np.isfinite(magnitude)]

        if len(valid_mag) == 0:
            return default

        magnitude_mean = np.mean(valid_mag)
        magnitude_std = np.std(valid_mag)
        magnitude_max = np.max(valid_mag)

        # Detect spikes (sudden velocity changes)
        if len(valid_mag) > 1 and magnitude_std > 0:
            velocity_changes = np.abs(np.diff(valid_mag))
            threshold = self.spike_threshold * magnitude_std
            spike_ratio = np.mean(velocity_changes > threshold)
        else:
            spike_ratio = 0.0

        return {
            "magnitude_mean": magnitude_mean,
            "magnitude_std": magnitude_std,
            "magnitude_max": magnitude_max,
            "spike_ratio": spike_ratio,
        }

    def _extract_fom_features(self, df: pd.DataFrame | None) -> dict[str, float]:
        """Extract Figure of Merit features."""
        default = {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "below_threshold_ratio": np.nan,
            "degradation_trend": 0.0,
        }

        if df is None or df.empty:
            return default

        # Find FoM column
        fom_col = self._find_fom_column(df)
        if fom_col is None:
            return default

        fom = df[fom_col].values
        valid_fom = fom[np.isfinite(fom)]

        if len(valid_fom) == 0:
            return default

        fom_mean = np.mean(valid_fom)
        fom_std = np.std(valid_fom)
        fom_min = np.min(valid_fom)
        below_threshold = np.mean(valid_fom < self.fom_threshold)

        # Compute trend (linear regression slope)
        if len(valid_fom) > 10:
            x = np.arange(len(valid_fom))
            slope = np.polyfit(x, valid_fom, 1)[0]
            # Normalize by expected FoM scale
            degradation_trend = slope * len(valid_fom)
        else:
            degradation_trend = 0.0

        return {
            "mean": fom_mean,
            "std": fom_std,
            "min": fom_min,
            "below_threshold_ratio": below_threshold,
            "degradation_trend": degradation_trend,
        }

    def _extract_altitude_features(self, df: pd.DataFrame | None) -> dict[str, float]:
        """Extract altitude features."""
        default = {"mean": np.nan, "std": np.nan, "invalid_ratio": np.nan}

        if df is None or df.empty:
            return default

        # Find altitude column
        alt_col = self._find_altitude_column(df)
        if alt_col is None:
            return default

        altitude = df[alt_col].values

        # Valid values
        valid_mask = np.isfinite(altitude)
        valid_alt = altitude[valid_mask]

        if len(valid_alt) == 0:
            return {"mean": np.nan, "std": np.nan, "invalid_ratio": 1.0}

        # Check range validity
        in_range = (valid_alt >= self.altitude_range[0]) & (valid_alt <= self.altitude_range[1])
        invalid_count = np.sum(~valid_mask) + np.sum(~in_range)
        invalid_ratio = invalid_count / len(altitude)

        return {
            "mean": np.mean(valid_alt),
            "std": np.std(valid_alt),
            "invalid_ratio": invalid_ratio,
        }

    def _estimate_beam_failure(
        self,
        velocity_df: pd.DataFrame | None,
        fom_df: pd.DataFrame | None,
    ) -> float:
        """Estimate beam failure ratio from velocity/FoM patterns."""
        if velocity_df is None:
            return 0.0

        # Look for beam-specific columns
        beam_cols = [c for c in velocity_df.columns if "beam" in c.lower()]

        if len(beam_cols) == 0:
            # Estimate from velocity NaN patterns
            vel_cols = self._find_velocity_columns(velocity_df)
            if vel_cols is None:
                return 0.0

            nan_counts = sum(velocity_df[c].isna().sum() for c in vel_cols)
            total_points = len(velocity_df) * len(vel_cols)
            return nan_counts / total_points if total_points > 0 else 0.0

        # Use beam columns directly
        failure_count = 0
        total_beams = 0
        for col in beam_cols:
            values = velocity_df[col].values
            failure_count += np.sum(~np.isfinite(values))
            total_beams += len(values)

        return failure_count / total_beams if total_beams > 0 else 0.0

    def _compute_altitude_depth_correlation(
        self,
        altitude_df: pd.DataFrame | None,
        ctd_df: pd.DataFrame | None,
    ) -> float:
        """Compute correlation between DVL altitude and CTD depth."""
        if altitude_df is None or ctd_df is None:
            return np.nan

        alt_col = self._find_altitude_column(altitude_df)
        depth_col = self._find_depth_column(ctd_df)

        if alt_col is None or depth_col is None:
            return np.nan

        # Need to align timestamps
        # Resample to common time base
        try:
            alt_series = altitude_df[alt_col].resample("1s").mean()
            depth_series = ctd_df[depth_col].resample("1s").mean()

            # Align indices
            common_idx = alt_series.index.intersection(depth_series.index)
            if len(common_idx) < 10:
                return np.nan

            alt_vals = alt_series.loc[common_idx].values
            depth_vals = depth_series.loc[common_idx].values

            valid_mask = np.isfinite(alt_vals) & np.isfinite(depth_vals)
            if np.sum(valid_mask) < 10:
                return np.nan

            # Altitude + depth should be relatively constant (bottom depth)
            # Or inversely correlated if depth changes
            correlation = np.corrcoef(alt_vals[valid_mask], depth_vals[valid_mask])[0, 1]
            return correlation if np.isfinite(correlation) else 0.0

        except Exception:
            return np.nan

    def _compute_velocity_acceleration_consistency(
        self,
        velocity_df: pd.DataFrame | None,
        imu_df: pd.DataFrame | None,
    ) -> float:
        """Compute consistency between DVL velocity and IMU acceleration."""
        if velocity_df is None or imu_df is None:
            return np.nan

        vel_cols = self._find_velocity_columns(velocity_df)
        accel_cols = self._find_accel_columns(imu_df)

        if vel_cols is None or accel_cols is None:
            return np.nan

        try:
            # Resample to common time
            vx = velocity_df[vel_cols[0]].resample("100ms").mean()

            # Compute velocity derivative (should correlate with acceleration)
            vel_diff = vx.diff() / 0.1  # Approximate acceleration

            ax = imu_df[accel_cols[0]].resample("100ms").mean()

            common_idx = vel_diff.index.intersection(ax.index)
            if len(common_idx) < 10:
                return np.nan

            v_acc = vel_diff.loc[common_idx].values
            a_vals = ax.loc[common_idx].values

            valid_mask = np.isfinite(v_acc) & np.isfinite(a_vals)
            if np.sum(valid_mask) < 10:
                return np.nan

            correlation = np.corrcoef(v_acc[valid_mask], a_vals[valid_mask])[0, 1]
            return correlation if np.isfinite(correlation) else 0.0

        except Exception:
            return np.nan

    def _find_velocity_columns(self, df: pd.DataFrame) -> tuple[str, str, str] | None:
        """Find velocity columns."""
        patterns = [
            ("velocity.x", "velocity.y", "velocity.z"),
            ("vx", "vy", "vz"),
            ("vel_x", "vel_y", "vel_z"),
        ]
        for pattern in patterns:
            if all(p in df.columns for p in pattern):
                return pattern
        return None

    def _find_fom_column(self, df: pd.DataFrame) -> str | None:
        """Find Figure of Merit column."""
        for col in ["figure_of_merit", "fom", "quality"]:
            if col in df.columns:
                return col
        return None

    def _find_altitude_column(self, df: pd.DataFrame) -> str | None:
        """Find altitude column."""
        for col in ["altitude", "alt", "range"]:
            if col in df.columns:
                return col
        return None

    def _find_depth_column(self, df: pd.DataFrame) -> str | None:
        """Find depth column."""
        for col in ["depth", "pressure_depth"]:
            if col in df.columns:
                return col
        return None

    def _find_accel_columns(self, df: pd.DataFrame) -> tuple[str, str, str] | None:
        """Find accelerometer columns."""
        patterns = [
            ("linear_acceleration.x", "linear_acceleration.y", "linear_acceleration.z"),
            ("accel_x", "accel_y", "accel_z"),
        ]
        for pattern in patterns:
            if all(p in df.columns for p in pattern):
                return pattern
        return None


def analyze_dvl_quality(
    velocity_df: pd.DataFrame | None = None,
    altitude_df: pd.DataFrame | None = None,
    fom_df: pd.DataFrame | None = None,
) -> dict[str, bool]:
    """Quick DVL data quality check.

    Returns:
        Dictionary of quality indicators.
    """
    extractor = DVLFeatureExtractor()
    features = extractor.extract(velocity_df, altitude_df, fom_df)

    return {
        "velocity_valid": features.velocity_magnitude_max < 10,
        "fom_good": features.fom_mean > 0.7,
        "altitude_valid": features.altitude_invalid_ratio < 0.1,
        "no_beam_failures": features.beam_failure_ratio < 0.1,
        "no_velocity_spikes": features.velocity_spike_ratio < 0.05,
    }
