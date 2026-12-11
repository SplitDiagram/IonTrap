
from dataclasses import dataclass, field, asdict
import math

import numpy as np


@dataclass
class BackgroundStats:
    """
    Background brightness and noise measurements.

    Produced by BackgroundEstimator.
    """

    level: float
    noise: float

    def __post_init__(self) -> None:
        for name in ("level", "noise"):
            value = getattr(self, name)

            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")

        if self.noise < 0:
            raise ValueError("noise cannot be negative")


@dataclass
class RegionStats:
    """
    Measurements from thresholding and connected components.

    Produced by RegionAnalyzer.
    """

    region_count: int
    largest_region_area: int
    total_bright_area: int
    total_signal: float

    def __post_init__(self) -> None:
        for name in (
            "region_count",
            "largest_region_area",
            "total_bright_area",
        ):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")

            if value < 0:
                raise ValueError(f"{name} cannot be negative")

        if not isinstance(self.total_signal, (int, float)) or isinstance(
            self.total_signal, bool
        ):
            raise TypeError("total_signal must be numeric")

        if not math.isfinite(self.total_signal):
            raise ValueError("total_signal must be finite")

        if self.total_signal < 0:
            raise ValueError("total_signal cannot be negative")

        if self.largest_region_area > self.total_bright_area:
            raise ValueError(
                "largest_region_area cannot exceed total_bright_area"
            )

        if self.region_count == 0:
            if self.largest_region_area != 0 or self.total_bright_area != 0:
                raise ValueError(
                    "Region areas must be zero when region_count is zero"
                )

        if self.region_count > 0 and self.largest_region_area == 0:
            raise ValueError(
                "largest_region_area must be positive when regions exist"
            )

        if self.region_count > 0:
            minimum_total_area = (
                self.largest_region_area
                + self.region_count - 1
            )

            if self.total_bright_area < minimum_total_area:
                raise ValueError(
                    "total_bright_area is too small "
                    "for the number of regions"
                )


@dataclass
class SpotStats:
    """
    Measurements from local peak and blob analysis.

    Produced by SpotAnalyzer.
    """

    peak_count: int
    max_peak_prominence: float
    blob_count: int
    largest_blob_sigma: float
    spot_width: float | None = None
    gaussian_fit_error: float | None = None

    def __post_init__(self) -> None:
        for name in ("peak_count", "blob_count"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")

            if value < 0:
                raise ValueError(f"{name} cannot be negative")

        for name in (
            "max_peak_prominence",
            "largest_blob_sigma",
            "spot_width",
            "gaussian_fit_error",
        ):
            value = getattr(self, name)

            if value is None and name in (
                "spot_width",
                "gaussian_fit_error",
            ):
                continue

            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")

            if value < 0:
                raise ValueError(f"{name} cannot be negative")

        if self.peak_count == 0 and self.max_peak_prominence != 0:
            raise ValueError(
                "max_peak_prominence must be zero when no peaks exist"
            )

        if self.blob_count == 0 and self.largest_blob_sigma != 0:
            raise ValueError(
                "largest_blob_sigma must be zero when no blobs exist"
            )

        if self.blob_count > 0 and self.largest_blob_sigma <= 0:
            raise ValueError(
                "largest_blob_sigma must be positive when blobs exist"
            )

@dataclass
class ImageFeatures:
    """
    Combined feature evidence extracted from one PreparedImage.

    This is the common input for feature-based ion classifiers.

    Missing optional features are represented by None.
    """

    source_id: str
    background: BackgroundStats
    regions: RegionStats
    spots: SpotStats
    signal_to_noise: float
    feature_version: str = "v1"
    quality_flags: list[str] = field(default_factory=list)

    # Fixed feature order used by future ML models.
    FEATURE_NAMES = (
        "background_level",
        "background_noise",
        "signal_to_noise",
        "region_count",
        "largest_region_area",
        "total_bright_area",
        "total_signal",
        "peak_count",
        "max_peak_prominence",
        "blob_count",
        "largest_blob_sigma",
        "spot_width",
        "gaussian_fit_error",
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a non-empty string")

        if not isinstance(self.background, BackgroundStats):
            raise TypeError("background must be BackgroundStats")

        if not isinstance(self.regions, RegionStats):
            raise TypeError("regions must be RegionStats")

        if not isinstance(self.spots, SpotStats):
            raise TypeError("spots must be SpotStats")

        if (
            isinstance(self.signal_to_noise, bool)
            or not isinstance(self.signal_to_noise, (int, float))
        ):
            raise TypeError("signal_to_noise must be numeric")

        if not math.isfinite(self.signal_to_noise):
            raise ValueError("signal_to_noise must be finite")

        if self.signal_to_noise < 0:
            raise ValueError("signal_to_noise cannot be negative")

        if (
            not isinstance(self.feature_version, str)
            or not self.feature_version.strip()
        ):
            raise ValueError("feature_version must be a non-empty string")

        if not isinstance(self.quality_flags, list):
            raise TypeError("quality_flags must be a list")

        if not all(
            isinstance(flag, str) and bool(flag.strip())
            for flag in self.quality_flags
        ):
            raise ValueError(
                "quality_flags must contain non-empty strings"
            )

    def to_dict(self) -> dict:
        """
        Return a flattened dictionary suitable for logging,
        debugging or creating dataset CSV files.
        """

        return {
            "source_id": self.source_id,
            "background_level": self.background.level,
            "background_noise": self.background.noise,
            "signal_to_noise": self.signal_to_noise,
            "region_count": self.regions.region_count,
            "largest_region_area": self.regions.largest_region_area,
            "total_bright_area": self.regions.total_bright_area,
            "total_signal": self.regions.total_signal,
            "peak_count": self.spots.peak_count,
            "max_peak_prominence": self.spots.max_peak_prominence,
            "blob_count": self.spots.blob_count,
            "largest_blob_sigma": self.spots.largest_blob_sigma,
            "spot_width": self.spots.spot_width,
            "gaussian_fit_error": self.spots.gaussian_fit_error,
            "feature_version": self.feature_version,
            "quality_flags": list(self.quality_flags),
        }

    def to_vector(self) -> np.ndarray:
        """
        Export features in a fixed order as float32.

        Missing optional features become NaN.
        Rejects values that would overflow float32.
        """

        data = self.to_dict()
        float32_max = float(np.finfo(np.float32).max)

        values = []

        for name in self.FEATURE_NAMES:
            value = data[name]

            if value is None:
                values.append(np.nan)
                continue

            if abs(value) > float32_max:
                raise ValueError(
                    f"{name} exceeds the float32 range"
                )

            values.append(value)

        return np.asarray(values, dtype=np.float32)
