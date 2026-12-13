
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter

from src.preprocessing.prepared_image import PreparedImage

from .feature_extraction_config import FeatureExtractionConfig
from .image_features import ImageFeatures
from .background_estimator import BackgroundEstimator
from .region_analyzer import RegionAnalyzer
from .spot_analyzer import SpotAnalyzer


class ImageFeatureExtractor:
    """
    Coordinates classical computer-vision feature extraction.

    Input:
        PreparedImage containing a 2D float32 image.

    Output:
        ImageFeatures containing the numerical evidence vector.

    Pipeline:
        1. Receive and validate the PreparedImage.
        2. Estimate background on the original pixels.
        3. Make a separate Gaussian-smoothed copy.
        4. Send the smoothed image and background statistics to RegionAnalyzer.
        5. Send the original image, smoothed image and background statistics to SpotAnalyzer.
        6. Combine BackgroundStats, RegionStats and SpotStats.
        7. Calculate the global SNR proxy, attach quality flags and return ImageFeatures.

    Does not load files, modify inputs or classify ions.
    """

    def __init__(
        self,
        config: FeatureExtractionConfig,
        background_estimator: BackgroundEstimator | None = None,
        region_analyzer: RegionAnalyzer | None = None,
        spot_analyzer: SpotAnalyzer | None = None,
    ) -> None:

        if not isinstance(config, FeatureExtractionConfig):
            raise TypeError(
                "config must be FeatureExtractionConfig"
            )

        config.validate()

        self.config = config

        # Allow dependency injection for testing.
        self.background_estimator = (
            background_estimator
            if background_estimator is not None
            else BackgroundEstimator()
        )

        self.region_analyzer = (
            region_analyzer
            if region_analyzer is not None
            else RegionAnalyzer()
        )

        self.spot_analyzer = (
            spot_analyzer
            if spot_analyzer is not None
            else SpotAnalyzer()
        )

    def extract(
        self,
        prepared_image: PreparedImage
    ) -> ImageFeatures:
        """
        Extract the numerical features from one prepared image.

        This is the main method used by future classifiers.
        """

        features, _ = self.extract_with_diagnostics(
            prepared_image
        )

        return features

    def extract_with_diagnostics(
        self,
        prepared_image: PreparedImage
    ) -> tuple[ImageFeatures, dict]:
        """
        Extract features and return intermediate diagnostics.

        Diagnostics are intended for development and
        scientific inspection, not final classification.

        Returns:
            (ImageFeatures, diagnostics)
        """

        # 1. Validate the input data structure.
        if not isinstance(prepared_image, PreparedImage):
            raise TypeError(
                "prepared_image must be PreparedImage"
            )

        # Revalidate mutable input data.
        self._validate_pixels(prepared_image.pixels)

        # Snapshot configuration for this extraction.
        config = replace(self.config)
        config.validate()

        # Keep original image data unchanged.
        original = prepared_image.pixels.astype(
            np.float64,
            copy=True
        )

        # 2. Estimate background using unsmoothed pixels.
        background = self.background_estimator.estimate(
            original,
            config
        )

        # 3. Create the working image for region/peak detection.
        if config.gaussian_sigma > 0:
            smoothed = gaussian_filter(
                original,
                sigma=config.gaussian_sigma,
                mode="reflect",
                truncate=4.0,
            )
        else:
            smoothed = original.copy()

        # 4. Connected-region analysis.
        regions, region_diagnostics = (
            self.region_analyzer.analyze_with_diagnostics(
                smoothed,
                background,
                config
            )
        )

        # 5. Peak, blob and optional Gaussian analysis.
        spots, spot_diagnostics = (
            self.spot_analyzer.analyze_with_diagnostics(
                original,
                smoothed,
                background,
                config
            )
        )

        # 6. Calculate a simple global signal-to-noise proxy.
        signal_to_noise, snr_available = (
            self._calculate_signal_to_noise(
                original,
                background.level,
                background.noise,
            )
        )

        # 7. Record meaningful numerical warnings.
        # Preserve warnings from preprocessing and add
        # any new warnings discovered during feature extraction.
        quality_flags = list(prepared_image.quality_flags)

        if background.noise == 0:
            quality_flags.append(
                "zero_background_noise"
            )

        if not snr_available:
            quality_flags.append(
                "snr_unavailable"
            )

        if float(np.max(original)) <= background.level:
            quality_flags.append(
                "no_positive_signal_above_background"
            )

        threshold = region_diagnostics["threshold"]

        if threshold >= float(np.max(smoothed)):
            quality_flags.append(
                "region_threshold_exceeds_image_maximum"
            )

        # 8. Build the structured evidence vector.
        features = ImageFeatures(
            source_id=prepared_image.source_id,
            background=background,
            regions=regions,
            spots=spots,
            signal_to_noise=signal_to_noise,
            feature_version=config.feature_version,
            quality_flags=quality_flags,
        )

        # 9. Diagnostic arrays for inspection tools.
        diagnostics = {
            "original_image": original,
            "smoothed_image": smoothed,
            "background": background,
            "regions": region_diagnostics,
            "spots": spot_diagnostics,
            "signal_to_noise_available": snr_available,
            "config": config,
        }

        return features, diagnostics

    def _calculate_signal_to_noise(
        self,
        image: np.ndarray,
        background_level: float,
        background_noise: float,
    ) -> tuple[float, bool]:
        """
        Calculate a simple global maximum-contrast/noise proxy.

        SNR = max(max(image) - background_level, 0)
              / background_noise

        Returns (0.0, False) if the noise estimate
        is zero or the result cannot be represented.

        This is a descriptive proxy, not calibrated
        photon-counting SNR.
        """

        if background_noise <= 0:
            return 0.0, False

        signal = max(
            float(np.max(image)) - background_level,
            0.0
        )

        snr = signal / background_noise

        # Match the representable range of our future
        # float32 evidence vector.
        float32_max = float(
            np.finfo(np.float32).max
        )

        if not np.isfinite(snr) or snr > float32_max:
            return 0.0, False

        return float(snr), True

    def _validate_pixels(
        self,
        pixels: np.ndarray
    ) -> None:
        """
        Verify that the input still satisfies
        the PreparedImage pixel contract.
        """

        if not isinstance(pixels, np.ndarray):
            raise TypeError(
                "Prepared image pixels must be a NumPy array"
            )

        if pixels.ndim != 2 or pixels.size == 0:
            raise ValueError(
                "Prepared image must be a non-empty 2D array"
            )

        if pixels.dtype != np.float32:
            raise TypeError(
                "Prepared image pixels must be float32"
            )

        if not np.isfinite(pixels).all():
            raise ValueError(
                "Prepared image contains non-finite pixels"
            )
