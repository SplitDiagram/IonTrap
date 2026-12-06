
import numpy as np

from .preprocessing_config import PreprocessingConfig


class IntensityProcessor:
    """
    Converts image intensities into a consistent representation.

    Responsibilities:
        1. Convert RGB/RGBA images to grayscale.
        2. Preserve existing grayscale pixel values.
        3. Convert intensities into float32.
        4. Apply configured intensity normalisation.

    Does not crop, resize, denoise or modify the original image.
    """

    def to_grayscale(self, pixels: np.ndarray) -> np.ndarray:
        """
        Convert a 2D or 3D image into a 2D grayscale array.

        Supports:
            (H, W)       - grayscale
            (H, W, 3)    - RGB
            (H, W, 4)    - RGBA

        Returns a new float32 array.
        """

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if pixels.ndim not in (2, 3):
            raise ValueError(
                "Image must be 2D grayscale or 3D RGB/RGBA"
            )

        if pixels.size == 0:
            raise ValueError("Image cannot be empty")

        if not (
            np.issubdtype(pixels.dtype, np.integer)
            or np.issubdtype(pixels.dtype, np.floating)
        ):
            raise TypeError(
                "Image pixels must contain real numeric values "
                "(integer or floating-point)"
            )
        if not np.isfinite(pixels).all():
            raise ValueError("Image contains non-finite values")

        # Already grayscale: preserve intensity values.
        if pixels.ndim == 2:
            return pixels.astype(np.float32, copy=True)

        if pixels.shape[2] not in (3, 4):
            raise ValueError(
                "Colour images must have 3 or 4 channels"
            )

        # Work with RGB channels.
        # Alpha is ignored in V1 because our camera images
        # are expected to be opaque.
        rgb = pixels[:, :, :3].astype(np.float32)

        # Standard luminance-weighted RGB conversion.
        grayscale = (
            0.299 * rgb[:, :, 0]
            + 0.587 * rgb[:, :, 1]
            + 0.114 * rgb[:, :, 2]
        )

        return grayscale.astype(np.float32)

    def normalize(
        self,
        pixels: np.ndarray,
        config: PreprocessingConfig
    ) -> np.ndarray:
        """
        Apply configured intensity scaling.

        'fixed':
            (pixels - black_level) / signal_scale
            Then clip to [0, 1].

        'none':
            Preserve raw numerical values, converted to float32.

        Returns a new array.
        """

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if pixels.ndim != 2:
            raise ValueError(
                "Normalization expects a 2D grayscale image"
            )

        if pixels.size == 0:
            raise ValueError("Image cannot be empty")

        if not (
            np.issubdtype(pixels.dtype, np.integer)
            or np.issubdtype(pixels.dtype, np.floating)
        ):
            raise TypeError(
                "Image pixels must contain real numeric values "
                "(integer or floating-point)"
            )

        if not np.isfinite(pixels).all():
            raise ValueError("Image contains non-finite values")

        config.validate()

        # No normalisation: retain original numerical values
        # while converting to float32.
        if config.intensity_mode == "none":
            return pixels.astype(np.float32, copy=True)

        # Use float64 for intermediate arithmetic to avoid
        # overflow/underflow with extreme configuration values.
        image = pixels.astype(np.float64, copy=True)

        image = (
            image - config.black_level
        ) / config.signal_scale

        # Final classifier representation is float32.
        return np.clip(image, 0.0, 1.0).astype(np.float32)
    

    def process(
        self,
        pixels: np.ndarray,
        config: PreprocessingConfig
    ) -> np.ndarray:
        """
        Convert to grayscale and normalise intensities.
        """

        grayscale = self.to_grayscale(pixels)

        return self.normalize(grayscale, config)
