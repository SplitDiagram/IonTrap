
import json
import math

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FeatureExtractionConfig:
    """
    Configuration for classical ion-image feature extraction.

    Controls background estimation, smoothing,
    thresholding, region detection, peak detection,
    blob detection and optional Gaussian fitting.

    Parameter values are initial defaults only.
    They must be tuned and validated using real images.
    """

    # Background estimation
    background_method: str = "median_mad"

    # Gaussian smoothing (pixels)
    gaussian_sigma: float = 1.0

    # Connected region detection
    threshold_k: float = 4.0
    min_region_area: int = 3

    # Local peak detection
    min_peak_distance: int = 4
    min_peak_prominence: float = 0.05

    # Laplacian of Gaussian blob detection
    blob_min_sigma: float = 1.0
    blob_max_sigma: float = 8.0
    enable_blob_detection: bool = True

    # Optional Gaussian spot fitting
    enable_gaussian_fit: bool = False

    # Configuration / feature schema version
    feature_version: str = "v1"

    # Independent detector tuning. Append to preserve existing positional arguments.
    peak_baseline_window: int = 9
    min_log_response: float = 0.05

    def validate(self) -> None:
        """
        Validate the configuration.

        Raises ValueError or TypeError for invalid settings.
        """

        if self.background_method != "median_mad":
            raise ValueError(
                "Unsupported background_method. "
                "Currently only 'median_mad' is supported."
            )

        # Floating-point parameters and their constraints.
        float_params = {
            "gaussian_sigma": (self.gaussian_sigma, 0.0),
            "threshold_k": (self.threshold_k, 0.0),
            "min_peak_prominence": (self.min_peak_prominence, 0.0),
            "min_log_response": (self.min_log_response, 0.0),
            "blob_min_sigma": (self.blob_min_sigma, 0.0),
            "blob_max_sigma": (self.blob_max_sigma, 0.0),
        }

        for name, (value, minimum) in float_params.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise TypeError(
                    f"{name} must be a finite numeric value"
                )

            # Smoothing and detector contrast thresholds can be zero.
            if name in ("gaussian_sigma", "min_peak_prominence", "min_log_response"):
                if value < minimum:
                    raise ValueError(
                        f"{name} must be >= {minimum}"
                    )
            else:
                if value <= minimum:
                    raise ValueError(
                        f"{name} must be > {minimum}"
                    )

        # Positive integer parameters.
        int_params = {
            "min_region_area": self.min_region_area,
            "min_peak_distance": self.min_peak_distance,
            "peak_baseline_window": self.peak_baseline_window,
        }

        for name, value in int_params.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
            ):
                raise TypeError(
                    f"{name} must be an integer"
                )

            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero"
                )

        if self.peak_baseline_window % 2 == 0:
            raise ValueError("peak_baseline_window must be odd")

        if self.blob_max_sigma < self.blob_min_sigma:
            raise ValueError(
                "blob_max_sigma must be >= blob_min_sigma"
            )

        if not isinstance(self.enable_blob_detection, bool):
            raise TypeError(
                "enable_blob_detection must be a boolean"
            )

        if not isinstance(self.enable_gaussian_fit, bool):
            raise TypeError(
                "enable_gaussian_fit must be a boolean"
            )

        if (
            not isinstance(self.feature_version, str)
            or not self.feature_version.strip()
        ):
            raise ValueError(
                "feature_version must be a non-empty string"
            )

    @classmethod
    def from_json(
        cls,
        path: str | Path
    ) -> "FeatureExtractionConfig":
        """
        Load configuration from a JSON file.

        Unknown fields raise TypeError rather than
        being silently ignored.
        """

        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            settings = json.load(file)

        if not isinstance(settings, dict):
            raise ValueError(
                "Configuration JSON must contain an object"
            )

        config = cls(**settings)
        config.validate()

        return config
