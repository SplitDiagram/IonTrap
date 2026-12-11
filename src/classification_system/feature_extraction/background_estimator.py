
import numpy as np

from .feature_extraction_config import FeatureExtractionConfig
from .image_features import BackgroundStats


class BackgroundEstimator:
    """
    Estimates the background intensity and noise of a grayscale image.

    V1 algorithm:
        - Median for background level
        - Median Absolute Deviation (MAD) for noise

    The original image is never modified.

    Assumes most pixels represent background.
    This assumption may fail for large ion clouds or
    strongly nonuniform scattered light.
    """

    MAD_SCALE = 1.4826

    def estimate(
        self,
        image: np.ndarray,
        config: FeatureExtractionConfig
    ) -> BackgroundStats:
        """
        Estimate the background level and noise.

        Args:
            image:
                A 2D grayscale NumPy array.
                Usually a PreparedImage's pixels.

            config:
                Validated feature-extraction settings.

        Returns:
            BackgroundStats:
                level: estimated background intensity
                noise: robust background variation estimate
        """

        self._validate_image(image)

        if not isinstance(config, FeatureExtractionConfig):
            raise TypeError(
                "config must be a FeatureExtractionConfig"
            )

        config.validate()

        if config.background_method != "median_mad":
            raise ValueError(
                "Unsupported background estimation method"
            )

        # Use float64 for stable intermediate calculations.
        # This also avoids modifying the original array.
        pixels = image.astype(np.float64, copy=True)

        # Step 1: Estimate typical background brightness.
        background_level = np.median(pixels)

        # Step 2: Measure deviations from the background.
        deviations = np.abs(pixels - background_level)

        # Step 3: Estimate the noise scale using MAD.
        mad = np.median(deviations)
        background_noise = self.MAD_SCALE * mad

        # Convert NumPy scalars into standard Python floats.
        return BackgroundStats(
            level=float(background_level),
            noise=float(background_noise)
        )

    def _validate_image(self, image: np.ndarray) -> None:
        """
        Validate the image before background estimation.
        """

        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.ndim != 2:
            raise ValueError(
                "BackgroundEstimator expects a 2D grayscale image"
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
