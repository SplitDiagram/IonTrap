
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from .feature_extraction_config import FeatureExtractionConfig
from .image_features import BackgroundStats, SpotStats


class SpotAnalyzer:
    """
    Detects and measures bright spot candidates.

    Techniques:
        1. Local maxima on a smoothed image.
        2. Multi-scale Laplacian of Gaussian (LoG) blobs.
        3. Optional Gaussian fitting of the strongest peak.

    Inputs are never modified.

    Peak and blob counts represent image features,
    NOT confirmed physical ion counts.
    """

    def analyze(
        self,
        original_image: np.ndarray,
        smoothed_image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig,
    ) -> SpotStats:
        stats, _ = self.analyze_with_diagnostics(
            original_image,
            smoothed_image,
            background,
            config,
        )
        return stats

    def analyze_with_diagnostics(
        self,
        original_image: np.ndarray,
        smoothed_image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig,
    ) -> tuple[SpotStats, dict]:
        """
        Analyse candidate bright spots.

        Returns:
            SpotStats and diagnostic information.

        Coordinates in diagnostics use (y, x).
        """

        self._validate_image(original_image)
        self._validate_image(smoothed_image)

        if original_image.shape != smoothed_image.shape:
            raise ValueError(
                "Original and smoothed images must have the same shape"
            )

        if not isinstance(background, BackgroundStats):
            raise TypeError("background must be BackgroundStats")

        # Revalidate mutable background measurements.
        background = BackgroundStats(
            level=background.level,
            noise=background.noise,
        )

        if not isinstance(config, FeatureExtractionConfig):
            raise TypeError(
                "config must be FeatureExtractionConfig"
            )

        config.validate()

        original = original_image.astype(np.float64, copy=False)
        smoothed = smoothed_image.astype(np.float64, copy=False)

        # 1. Find local intensity peaks.
        peaks = self._detect_peaks(
            smoothed, background, config
        )

        # 2. Find LoG blobs on the unsmoothed image.
        blobs = []

        if config.enable_blob_detection:
            blobs = self._detect_blobs(
                original, background, config
            )

        # 3. Optionally fit a Gaussian to the strongest peak.
        spot_width = None
        fit_error = None

        if config.enable_gaussian_fit and peaks:
            fit_result = self._fit_gaussian(
                original,
                peaks[0],
                config,
            )

            if fit_result is not None:
                spot_width, fit_error = fit_result

        max_prominence = (
            max(peak[2] for peak in peaks)
            if peaks else 0.0
        )

        largest_sigma = (
            max(blob[2] for blob in blobs)
            if blobs else 0.0
        )

        stats = SpotStats(
            peak_count=len(peaks),
            max_peak_prominence=float(max_prominence),
            blob_count=len(blobs),
            largest_blob_sigma=float(largest_sigma),
            spot_width=spot_width,
            gaussian_fit_error=fit_error,
        )

        diagnostics = {
            # (y, x, local_prominence)
            "peaks": peaks,

            # (y, x, sigma, LoG_response)
            "blobs": blobs,

            "gaussian_fit_success": (
                spot_width is not None
            ),
            "blob_detection_enabled": (
                config.enable_blob_detection
            ),
            "gaussian_fit_enabled": (
                config.enable_gaussian_fit
            ),
        }

        return stats, diagnostics

    def _detect_peaks(
        self,
        image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig,
    ) -> list[tuple[int, int, float]]:
        """
        Detect significant local maxima.

        Uses:
            - Background-relative intensity threshold.
            - Local median contrast (a prominence proxy).
            - Minimum distance between accepted peaks.

        This is NOT exact topographic peak prominence.
        """

        distance = config.min_peak_distance

        # Require a peak to stand above the estimated background.
        threshold = (
            background.level
            + config.threshold_k * background.noise
        )

        if not math.isfinite(threshold):
            raise ValueError("Calculated peak threshold is not finite")

        # Estimate the nearby intensity baseline.
        window = 2 * max(distance, 2) + 1

        local_baseline = ndimage.median_filter(
            image,
            size=window,
            mode="reflect",
        )

        prominence = image - local_baseline

        # Local maxima and significance criteria.
        neighbourhood_max = ndimage.maximum_filter(
            image,
            size=3,
            mode="reflect",
        )

        candidate_mask = (
            (image == neighbourhood_max)
            & (image > threshold)
            & (prominence >= config.min_peak_prominence)
            & (prominence > 0)
        )

        candidates = self._local_max_coordinates(
            image,
            candidate_mask,
        )

        # Prefer stronger local-contrast peaks.
        candidates.sort(
            key=lambda p: float(prominence[p[0], p[1]]),
            reverse=True,
        )

        selected = self._suppress_nearby(
            candidates,
            distance,
        )

        return [
            (int(y), int(x), float(prominence[y, x]))
            for y, x in selected
        ]

    def _detect_blobs(
        self,
        image: np.ndarray,
        background: BackgroundStats,
        config: FeatureExtractionConfig,
    ) -> list[tuple[int, int, float, float]]:
        """
        Detect bright blobs across multiple LoG scales.

        Uses scale-normalised -sigma^2 * GaussianLaplacian.

        The LoG response is positive for bright spot centres.
        """

        if config.blob_min_sigma == config.blob_max_sigma:
            scales = [float(config.blob_min_sigma)]
        else:
            scales = np.linspace(
                config.blob_min_sigma,
                config.blob_max_sigma,
                num=6,
            )

        # The LoG response has different units from
        # simple pixel prominence. This is an initial
        # configurable response threshold, not a
        # calibrated statistical confidence.
        response_threshold = max(
            float(config.min_peak_prominence),
            1e-12,
        )

        intensity_threshold = (
            background.level
            + config.threshold_k * background.noise
        )

        if not math.isfinite(intensity_threshold):
            raise ValueError("Calculated blob threshold is not finite")

        candidates = []

        for sigma in scales:
            sigma = float(sigma)

            response = -(
                sigma ** 2
            ) * ndimage.gaussian_laplace(
                image,
                sigma=sigma,
                mode="reflect",
            )

            neighbourhood_max = ndimage.maximum_filter(
                response,
                size=3,
                mode="reflect",
            )

            candidate_mask = (
                (response == neighbourhood_max)
                & (response > response_threshold)
                & (image > intensity_threshold)
            )

            coordinates = self._local_max_coordinates(
                response,
                candidate_mask,
            )

            for y, x in coordinates:
                candidates.append((
                    int(y),
                    int(x),
                    sigma,
                    float(response[y, x]),
                ))

        # Prefer the strongest response across scales.
        candidates.sort(
            key=lambda item: item[3],
            reverse=True,
        )

        # Suppress repeated detections of the same spot
        # at nearby positions and different scales.
        selected = []

        distance_sq = config.min_peak_distance ** 2

        for candidate in candidates:
            y, x, sigma, score = candidate

            duplicate = any(
                (y - other[0]) ** 2
                + (x - other[1]) ** 2
                < distance_sq
                for other in selected
            )

            if not duplicate:
                selected.append(candidate)

        return selected

    
    def _local_max_coordinates(
        self,
        image: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> list[tuple[int, int]]:
        """
        Return one coordinate per connected local-maximum plateau.
        """

        labels, _ = ndimage.label(
            candidate_mask,
            structure=np.ones((3, 3), dtype=np.uint8),
        )

        coordinates = []

        for label_id, region in enumerate(
            ndimage.find_objects(labels),
            start=1,
        ):
            if region is None:
                continue

            sub_labels = labels[region]
            mask = sub_labels == label_id
            sub_image = image[region]

            values = np.where(
                mask,
                sub_image,
                -np.inf,
            )

            local_y, local_x = np.unravel_index(
                np.argmax(values),
                values.shape,
            )

            coordinates.append((
                int(region[0].start + local_y),
                int(region[1].start + local_x),
            ))

        return coordinates




    def _suppress_nearby(
        self,
        coordinates: list[tuple[int, int]],
        min_distance: int,
    ) -> list[tuple[int, int]]:
        """
        Keep stronger candidates and remove nearby duplicates.

        Coordinates must already be sorted by strength.
        """

        selected = []
        distance_sq = min_distance ** 2

        for y, x in coordinates:
            too_close = any(
                (y - sy) ** 2 + (x - sx) ** 2
                < distance_sq
                for sy, sx in selected
            )

            if not too_close:
                selected.append((y, x))

        return selected

    def _fit_gaussian(
        self,
        image: np.ndarray,
        peak: tuple[int, int, float],
        config: FeatureExtractionConfig,
    ) -> tuple[float, float] | None:
        """
        Fit a single 2D Gaussian around one candidate peak.

        Returns:
            (mean_sigma_pixels, normalised_RMSE)

        Returns None if a meaningful fit cannot be obtained.

        This fits only ONE spot, not multiple overlapping spots.
        """

        y, x, _ = peak

        radius = max(
            4,
            int(math.ceil(config.blob_max_sigma * 2)),
        )

        height, width = image.shape

        y1 = max(0, y - radius)
        y2 = min(height, y + radius + 1)

        x1 = max(0, x - radius)
        x2 = min(width, x + radius + 1)

        patch = image[y1:y2, x1:x2]

        if min(patch.shape) < 5:
            return None

        yy, xx = np.indices(patch.shape)

        baseline = float(np.median(patch))
        amplitude = float(np.max(patch) - baseline)

        if amplitude <= 0:
            return None

        initial = [
            baseline,
            amplitude,
            float(x - x1),
            float(y - y1),
            2.0,
            2.0,
        ]

        max_sigma = float(max(patch.shape))

        lower = [
            -np.inf, 0.0, 0.0, 0.0, 0.5, 0.5
        ]

        upper = [
            np.inf,
            np.inf,
            patch.shape[1] - 1,
            patch.shape[0] - 1,
            max_sigma,
            max_sigma,
        ]

        def residuals(parameters):
            b, a, x0, y0, sx, sy = parameters

            model = b + a * np.exp(
                -0.5 * (
                    ((xx - x0) / sx) ** 2
                    + ((yy - y0) / sy) ** 2
                )
            )

            return (model - patch).ravel()

        try:
            fit = least_squares(
                residuals,
                x0=initial,
                bounds=(lower, upper),
                max_nfev=150,
            )
        except (ValueError, RuntimeError, FloatingPointError):
            return None

        if not fit.success:
            return None

        sx, sy = fit.x[4], fit.x[5]

        width_estimate = float((sx + sy) / 2)

        rmse = float(
            np.sqrt(np.mean(fit.fun ** 2))
        )

        relative_error = rmse / max(amplitude, 1e-12)

        if not (
            math.isfinite(width_estimate)
            and math.isfinite(relative_error)
        ):
            return None

        return width_estimate, float(relative_error)

    def _validate_image(self, image: np.ndarray) -> None:
        """
        Validate a 2D real-valued numerical image.
        """

        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.ndim != 2:
            raise ValueError(
                "SpotAnalyzer expects a 2D grayscale image"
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
