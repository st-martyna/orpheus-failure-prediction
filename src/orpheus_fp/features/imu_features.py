"""IMU-specific feature extraction.

Specialized features for Inertial Measurement Unit data including
quaternion validation, accelerometer saturation detection, and
heading-gyro consistency checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


@dataclass
class IMUFeatures:
    """Container for IMU-specific features."""

    # Quaternion validity
    quat_norm_mean: float
    quat_norm_std: float
    quat_norm_violation_ratio: float  # |q| not ~1

    # Accelerometer features
    accel_magnitude_mean: float
    accel_magnitude_std: float
    accel_saturation_ratio: float  # Near max range
    accel_gravity_deviation: float  # Deviation from 9.81 m/s^2

    # Gyroscope features
    gyro_magnitude_mean: float
    gyro_magnitude_std: float
    gyro_bias_estimate: float  # Estimated gyro bias
    gyro_saturation_ratio: float

    # Motion indicators
    is_stationary_ratio: float  # Fraction of time nearly stationary
    angular_activity: float  # Overall rotational activity

    # Consistency
    heading_gyro_consistency: float  # Heading rate vs gyro z

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return {
            "imu_quat_norm_mean": self.quat_norm_mean,
            "imu_quat_norm_std": self.quat_norm_std,
            "imu_quat_norm_violation_ratio": self.quat_norm_violation_ratio,
            "imu_accel_magnitude_mean": self.accel_magnitude_mean,
            "imu_accel_magnitude_std": self.accel_magnitude_std,
            "imu_accel_saturation_ratio": self.accel_saturation_ratio,
            "imu_accel_gravity_deviation": self.accel_gravity_deviation,
            "imu_gyro_magnitude_mean": self.gyro_magnitude_mean,
            "imu_gyro_magnitude_std": self.gyro_magnitude_std,
            "imu_gyro_bias_estimate": self.gyro_bias_estimate,
            "imu_gyro_saturation_ratio": self.gyro_saturation_ratio,
            "imu_is_stationary_ratio": self.is_stationary_ratio,
            "imu_angular_activity": self.angular_activity,
            "imu_heading_gyro_consistency": self.heading_gyro_consistency,
        }

    def to_array(self) -> np.ndarray:
        """Convert to feature array."""
        return np.array(list(self.to_dict().values()))


class IMUFeatureExtractor:
    """Extract IMU-specific features.

    Example:
        >>> extractor = IMUFeatureExtractor()
        >>> features = extractor.extract(imu_df, heading_df)
    """

    def __init__(
        self,
        accel_range: tuple[float, float] = (-20, 20),
        gyro_range: tuple[float, float] = (-5, 5),
        quat_norm_tolerance: float = 0.01,
        stationary_threshold: float = 0.1,
        saturation_margin: float = 0.95,
    ):
        """Initialize the extractor.

        Args:
            accel_range: Accelerometer range (m/s^2).
            gyro_range: Gyroscope range (rad/s).
            quat_norm_tolerance: Acceptable deviation from |q|=1.
            stationary_threshold: Threshold for stationary detection.
            saturation_margin: Fraction of range considered saturation.
        """
        self.accel_range = accel_range
        self.gyro_range = gyro_range
        self.quat_norm_tolerance = quat_norm_tolerance
        self.stationary_threshold = stationary_threshold
        self.saturation_margin = saturation_margin
        self.gravity = 9.81

    def extract(
        self,
        imu_df: pd.DataFrame,
        heading_df: pd.DataFrame | None = None,
    ) -> IMUFeatures:
        """Extract IMU features.

        Args:
            imu_df: DataFrame with IMU data. Expected columns include
                   orientation (w,x,y,z), linear_acceleration (x,y,z),
                   angular_velocity (x,y,z).
            heading_df: Optional DataFrame with heading data.

        Returns:
            IMUFeatures dataclass.
        """
        # Quaternion features
        quat_features = self._extract_quaternion_features(imu_df)

        # Accelerometer features
        accel_features = self._extract_accel_features(imu_df)

        # Gyroscope features
        gyro_features = self._extract_gyro_features(imu_df)

        # Motion features
        motion_features = self._extract_motion_features(imu_df)

        # Heading-gyro consistency
        consistency = self._compute_heading_gyro_consistency(imu_df, heading_df)

        return IMUFeatures(
            quat_norm_mean=quat_features["norm_mean"],
            quat_norm_std=quat_features["norm_std"],
            quat_norm_violation_ratio=quat_features["violation_ratio"],
            accel_magnitude_mean=accel_features["magnitude_mean"],
            accel_magnitude_std=accel_features["magnitude_std"],
            accel_saturation_ratio=accel_features["saturation_ratio"],
            accel_gravity_deviation=accel_features["gravity_deviation"],
            gyro_magnitude_mean=gyro_features["magnitude_mean"],
            gyro_magnitude_std=gyro_features["magnitude_std"],
            gyro_bias_estimate=gyro_features["bias_estimate"],
            gyro_saturation_ratio=gyro_features["saturation_ratio"],
            is_stationary_ratio=motion_features["stationary_ratio"],
            angular_activity=motion_features["angular_activity"],
            heading_gyro_consistency=consistency,
        )

    def _extract_quaternion_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract quaternion validity features."""
        # Try to find quaternion columns
        quat_cols = self._find_quaternion_columns(df)

        if quat_cols is None:
            return {"norm_mean": 1.0, "norm_std": 0.0, "violation_ratio": 0.0}

        w, x, y, z = [df[c].values for c in quat_cols]

        # Compute quaternion norms
        norms = np.sqrt(w**2 + x**2 + y**2 + z**2)
        valid_norms = norms[np.isfinite(norms)]

        if len(valid_norms) == 0:
            return {"norm_mean": np.nan, "norm_std": np.nan, "violation_ratio": 1.0}

        norm_mean = np.mean(valid_norms)
        norm_std = np.std(valid_norms)
        violations = np.abs(valid_norms - 1.0) > self.quat_norm_tolerance
        violation_ratio = np.mean(violations)

        return {
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "violation_ratio": violation_ratio,
        }

    def _extract_accel_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract accelerometer features."""
        accel_cols = self._find_accel_columns(df)

        if accel_cols is None:
            return {
                "magnitude_mean": np.nan,
                "magnitude_std": np.nan,
                "saturation_ratio": 0.0,
                "gravity_deviation": np.nan,
            }

        ax, ay, az = [df[c].values for c in accel_cols]

        # Compute magnitude
        magnitude = np.sqrt(ax**2 + ay**2 + az**2)
        valid_mag = magnitude[np.isfinite(magnitude)]

        if len(valid_mag) == 0:
            return {
                "magnitude_mean": np.nan,
                "magnitude_std": np.nan,
                "saturation_ratio": 0.0,
                "gravity_deviation": np.nan,
            }

        magnitude_mean = np.mean(valid_mag)
        magnitude_std = np.std(valid_mag)

        # Saturation detection
        sat_threshold = abs(self.accel_range[1]) * self.saturation_margin
        saturation_count = 0
        for a in [ax, ay, az]:
            valid_a = a[np.isfinite(a)]
            saturation_count += np.sum(np.abs(valid_a) >= sat_threshold)
        saturation_ratio = saturation_count / (3 * len(valid_mag))

        # Gravity deviation (should be ~9.81 when stationary)
        gravity_deviation = abs(magnitude_mean - self.gravity)

        return {
            "magnitude_mean": magnitude_mean,
            "magnitude_std": magnitude_std,
            "saturation_ratio": saturation_ratio,
            "gravity_deviation": gravity_deviation,
        }

    def _extract_gyro_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract gyroscope features."""
        gyro_cols = self._find_gyro_columns(df)

        if gyro_cols is None:
            return {
                "magnitude_mean": np.nan,
                "magnitude_std": np.nan,
                "bias_estimate": 0.0,
                "saturation_ratio": 0.0,
            }

        gx, gy, gz = [df[c].values for c in gyro_cols]

        # Compute magnitude
        magnitude = np.sqrt(gx**2 + gy**2 + gz**2)
        valid_mag = magnitude[np.isfinite(magnitude)]

        if len(valid_mag) == 0:
            return {
                "magnitude_mean": np.nan,
                "magnitude_std": np.nan,
                "bias_estimate": 0.0,
                "saturation_ratio": 0.0,
            }

        magnitude_mean = np.mean(valid_mag)
        magnitude_std = np.std(valid_mag)

        # Estimate bias from stationary periods (low magnitude)
        stationary_mask = valid_mag < self.stationary_threshold
        if np.sum(stationary_mask) > 10:
            # Bias is mean value during stationary periods
            valid_gx = gx[np.isfinite(gx)]
            valid_gy = gy[np.isfinite(gy)]
            valid_gz = gz[np.isfinite(gz)]
            if len(valid_gx) > 0:
                bias_estimate = np.sqrt(
                    np.mean(valid_gx[: len(stationary_mask)][stationary_mask]) ** 2
                    + np.mean(valid_gy[: len(stationary_mask)][stationary_mask]) ** 2
                    + np.mean(valid_gz[: len(stationary_mask)][stationary_mask]) ** 2
                )
            else:
                bias_estimate = 0.0
        else:
            bias_estimate = 0.0

        # Saturation detection
        sat_threshold = abs(self.gyro_range[1]) * self.saturation_margin
        saturation_count = 0
        for g in [gx, gy, gz]:
            valid_g = g[np.isfinite(g)]
            saturation_count += np.sum(np.abs(valid_g) >= sat_threshold)
        saturation_ratio = saturation_count / (3 * len(valid_mag))

        return {
            "magnitude_mean": magnitude_mean,
            "magnitude_std": magnitude_std,
            "bias_estimate": bias_estimate,
            "saturation_ratio": saturation_ratio,
        }

    def _extract_motion_features(self, df: pd.DataFrame) -> dict[str, float]:
        """Extract motion indicator features."""
        gyro_cols = self._find_gyro_columns(df)
        accel_cols = self._find_accel_columns(df)

        stationary_ratio = 0.0
        angular_activity = 0.0

        if gyro_cols is not None:
            gx, gy, gz = [df[c].values for c in gyro_cols]
            gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
            valid_gyro = gyro_mag[np.isfinite(gyro_mag)]

            if len(valid_gyro) > 0:
                stationary = valid_gyro < self.stationary_threshold
                stationary_ratio = np.mean(stationary)
                angular_activity = np.std(valid_gyro)

        return {
            "stationary_ratio": stationary_ratio,
            "angular_activity": angular_activity,
        }

    def _compute_heading_gyro_consistency(
        self,
        imu_df: pd.DataFrame,
        heading_df: pd.DataFrame | None,
    ) -> float:
        """Compute consistency between heading rate and gyro z."""
        if heading_df is None:
            return np.nan

        gyro_cols = self._find_gyro_columns(imu_df)
        if gyro_cols is None:
            return np.nan

        # Get gyro z
        gz = imu_df[gyro_cols[2]].values

        # Get heading
        heading_col = self._find_heading_column(heading_df)
        if heading_col is None:
            return np.nan

        heading = heading_df[heading_col].values

        # Compute heading rate (need timestamps)
        if not hasattr(heading_df.index, 'total_seconds'):
            return np.nan

        timestamps = heading_df.index.values.astype('datetime64[ns]').astype(float) / 1e9
        if len(timestamps) < 2:
            return np.nan

        heading_rate = np.gradient(np.unwrap(np.radians(heading)), timestamps)

        # Compare with gyro z (need to align)
        # For now, just return correlation if lengths match
        min_len = min(len(heading_rate), len(gz))
        if min_len < 10:
            return np.nan

        valid_mask = np.isfinite(heading_rate[:min_len]) & np.isfinite(gz[:min_len])
        if np.sum(valid_mask) < 10:
            return np.nan

        correlation = np.corrcoef(heading_rate[:min_len][valid_mask], gz[:min_len][valid_mask])[
            0, 1
        ]
        return correlation if np.isfinite(correlation) else 0.0

    def _find_quaternion_columns(self, df: pd.DataFrame) -> tuple[str, str, str, str] | None:
        """Find quaternion columns in DataFrame."""
        patterns = [
            ("orientation.w", "orientation.x", "orientation.y", "orientation.z"),
            ("quat_w", "quat_x", "quat_y", "quat_z"),
            ("w", "x", "y", "z"),
        ]
        for pattern in patterns:
            if all(p in df.columns for p in pattern):
                return pattern
        return None

    def _find_accel_columns(self, df: pd.DataFrame) -> tuple[str, str, str] | None:
        """Find accelerometer columns in DataFrame."""
        patterns = [
            ("linear_acceleration.x", "linear_acceleration.y", "linear_acceleration.z"),
            ("accel_x", "accel_y", "accel_z"),
            ("ax", "ay", "az"),
        ]
        for pattern in patterns:
            if all(p in df.columns for p in pattern):
                return pattern
        return None

    def _find_gyro_columns(self, df: pd.DataFrame) -> tuple[str, str, str] | None:
        """Find gyroscope columns in DataFrame."""
        patterns = [
            ("angular_velocity.x", "angular_velocity.y", "angular_velocity.z"),
            ("gyro_x", "gyro_y", "gyro_z"),
            ("gx", "gy", "gz"),
        ]
        for pattern in patterns:
            if all(p in df.columns for p in pattern):
                return pattern
        return None

    def _find_heading_column(self, df: pd.DataFrame) -> str | None:
        """Find heading column in DataFrame."""
        for col in ["heading", "yaw", "heading_deg"]:
            if col in df.columns:
                return col
        return None


def validate_imu_data(df: pd.DataFrame) -> dict[str, bool]:
    """Quick validation of IMU data quality.

    Args:
        df: IMU DataFrame.

    Returns:
        Dictionary of validation results.
    """
    extractor = IMUFeatureExtractor()
    features = extractor.extract(df)

    return {
        "quaternion_valid": features.quat_norm_violation_ratio < 0.05,
        "accel_not_saturated": features.accel_saturation_ratio < 0.01,
        "gyro_not_saturated": features.gyro_saturation_ratio < 0.01,
        "gravity_reasonable": features.accel_gravity_deviation < 2.0,
        "has_motion": features.is_stationary_ratio < 0.99,
    }
