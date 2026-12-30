
import math

import numpy as np


class ImageDisplayProcessor:
    """
    Display-only processing for camera images.

    Produces adjustable brightness/contrast renderings
    without changing the original acquired image.
    """

    @staticmethod
    def stretch(
        image: np.ndarray,
        lower: float,
        upper: float,
    ) -> np.ndarray:
        """
        Stretch the selected intensity range to 0-255.

        Pixels below lower become black.
        Pixels above upper become white.
        Pixels between are scaled linearly.

        Returns a new uint8 image.
        """

        ImageDisplayProcessor._validate_image(image)

        if type(lower) not in (int, float):
            raise TypeError("lower must be numeric")

        if type(upper) not in (int, float):
            raise TypeError("upper must be numeric")

        if not math.isfinite(lower):
            raise ValueError("lower must be finite")

        if not math.isfinite(upper):
            raise ValueError("upper must be finite")

        if upper <= lower:
            raise ValueError(
                "upper must be greater than lower"
            )

        span = upper - lower

        if not math.isfinite(span):
            raise ValueError(
                "Display intensity range must be finite"
            )

        # Use RGB channels only for colour display.
        # The original raw array remains unchanged.
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]

        pixels = image.astype(
            np.float64,
            copy=True,
        )

        # Clip first to avoid unnecessarily large
        # intermediate values.
        pixels = np.clip(
            pixels,
            lower,
            upper,
        )

        scaled = (
            (pixels - lower)
            / span
        )

        display = np.rint(
            scaled * 255.0
        ).astype(np.uint8)

        return display

    @staticmethod
    def histogram(
        image: np.ndarray,
        bins: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate an intensity histogram.

        Returns:
            counts:
                Number of pixels in each histogram bin.

            edges:
                Original intensity boundaries for the bins.

        Colour images use grayscale luminance so that
        each image pixel contributes once.
        """

        ImageDisplayProcessor._validate_image(image)

        if type(bins) is not int or bins <= 0:
            raise ValueError(
                "bins must be a positive integer"
            )

        if image.ndim == 3:

            rgb = image[:, :, :3].astype(
                np.float64
            )

            intensity = (
                0.299 * rgb[:, :, 0]
                + 0.587 * rgb[:, :, 1]
                + 0.114 * rgb[:, :, 2]
            )

        else:

            intensity = image.astype(
                np.float64
            )

        counts, edges = np.histogram(
            intensity,
            bins=bins,
        )

        return counts, edges

    @staticmethod
    def _validate_image(
        image: np.ndarray,
    ) -> None:
        """Validate an image before display processing."""

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "image must be a NumPy array"
            )

        if image.ndim not in (2, 3):
            raise ValueError(
                "Image must be 2D or 3D"
            )

        if image.size == 0:
            raise ValueError(
                "Image cannot be empty"
            )

        if image.ndim == 3:

            if image.shape[2] not in (3, 4):
                raise ValueError(
                    "Colour image must have 3 or 4 channels"
                )

        if image.dtype.kind not in ("u", "i", "f"):
            raise ValueError(
                "Image must contain real numerical values"
            )

        if not np.all(np.isfinite(image)):
            raise ValueError(
                "Image contains non-finite values"
            )
