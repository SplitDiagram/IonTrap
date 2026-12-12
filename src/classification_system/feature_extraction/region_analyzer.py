
import math

import numpy as np
from scipy import ndimage

from .feature_extraction_config import FeatureExtractionConfig
from .image_features import BackgroundStats, RegionStats


class RegionAnalyzer:
    """
    Finds and measures connected bright regions in a grayscale image.

    Processing:
        1. Calculate a background-relative threshold.
        2. Create a binary mask.
        3. Label connected components (8-connectivity).
        4. Remove regions smaller than min_region_area.
        5. Calculate region statistics.

    This class does not smooth, crop, classify or modify images.

    The caller decides whether to supply a smoothed image.
    """

    def analyze(
        self,
        image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig
    ) -> RegionStats:
        """
        Return region measurements without diagnostic arrays.
        """

        stats, _ = self.analyze_with_diagnostics(
            image, background, config
        )

        return stats

    def analyze_with_diagnostics(
        self,
        image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig
    ) -> tuple[RegionStats, dict]:
        """
        Analyse bright connected regions.

        Args:
            image:
                2D grayscale array. May already be smoothed.

            background:
                BackgroundStats from BackgroundEstimator.

            config:
                FeatureExtractionConfig containing threshold_k
                and min_region_area.

        Returns:
            (RegionStats, diagnostics)

        Diagnostics contain:
            threshold: float
            candidate_mask: bool ndarray
            accepted_mask: bool ndarray
            labels: int32 ndarray
            rejected_region_count: int
            zero_noise: bool
        """

        self._validate_image(image)

        if not isinstance(background, BackgroundStats):
            raise TypeError(
                "background must be BackgroundStats"
            )

        if not isinstance(config, FeatureExtractionConfig):
            raise TypeError(
                "config must be FeatureExtractionConfig"
            )

        config.validate()

        # Use float64 for reliable intermediate calculations.
        pixels = image.astype(np.float64, copy=False)

        # 1. Background-relative threshold.
        threshold = float(
            background.level
            + config.threshold_k * background.noise
        )

        if not math.isfinite(threshold):
            raise ValueError(
                "Calculated threshold must be finite"
            )

        # 2. Identify candidate bright pixels.
        candidate_mask = pixels > threshold

        # 3. Label connected regions.
        # A 3x3 structure includes diagonal neighbours.
        structure = np.ones((3, 3), dtype=np.uint8)

        labelled, candidate_count = ndimage.label(
            candidate_mask,
            structure=structure
        )

        # 4. Count the pixels in each connected region.
        # Label 0 represents background.
        areas = np.bincount(labelled.ravel())

        candidate_ids = np.arange(
            1, candidate_count + 1
        )

        accepted_ids = candidate_ids[
            areas[1:] >= config.min_region_area
        ]

        rejected_count = int(
            candidate_count - len(accepted_ids)
        )

        # 5. Relabel accepted components consecutively.
        # Rejected components become background (label 0).
        lookup = np.zeros(
            candidate_count + 1,
            dtype=np.int32
        )

        lookup[accepted_ids] = np.arange(
            1,
            len(accepted_ids) + 1,
            dtype=np.int32
        )

        accepted_labels = lookup[labelled]
        accepted_mask = accepted_labels > 0

        # 6. Calculate geometric statistics.
        region_count = int(len(accepted_ids))

        if region_count == 0:
            largest_area = 0
            total_area = 0
            total_signal = 0.0
        else:
            accepted_areas = areas[accepted_ids]

            largest_area = int(np.max(accepted_areas))
            total_area = int(np.sum(accepted_areas))

            # Sum only positive signal above background
            # inside accepted regions.
            signal_pixels = np.maximum(
                pixels[accepted_mask] - background.level,
                0.0
            )

            total_signal = float(
                np.sum(signal_pixels, dtype=np.float64)
            )

        # 7. Construct the existing RegionStats structure.
        stats = RegionStats(
            region_count=region_count,
            largest_region_area=largest_area,
            total_bright_area=total_area,
            total_signal=total_signal
        )

        # 8. Optional inspection information.
        diagnostics = {
            "threshold": threshold,
            "candidate_mask": candidate_mask,
            "accepted_mask": accepted_mask,
            "labels": accepted_labels,
            "rejected_region_count": rejected_count,
            "zero_noise": background.noise == 0.0,
        }

        return stats, diagnostics

    def _validate_image(self, image: np.ndarray) -> None:
        """
        Validate image shape, dtype and numerical values.
        """

        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.ndim != 2:
            raise ValueError(
                "RegionAnalyzer expects a 2D grayscale image"
            )

        if image.size == 0:
            raise ValueError("Image cannot be empty")

        if not (
            np.issubdtype(image.dtype, np.integer)
            or np.issubdtype(image.dtype, np.floating)
        ):
            raise TypeError(
                "Image must contain real numeric pixel values"
            )

        if not np.isfinite(image).all():
            raise ValueError(
                "Image contains non-finite pixel values"
            )
