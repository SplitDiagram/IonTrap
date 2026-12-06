
import numpy as np
from PIL import Image


class ImageFormatter:
    """
    Formats a 2D grayscale image to fixed output dimensions.

    - Preserves the original aspect ratio.
    - Resizes the image to fit within the target dimensions.
    - Adds padding to fill any remaining space.
    - Returns an independent float32 NumPy array.

    This class does not crop or normalise image intensities.
    """

    def format(
        self,
        pixels: np.ndarray,
        output_size: tuple[int, int]
    ) -> np.ndarray:
        """
        Format an image to the requested size.

        Args:
            pixels: 2D grayscale NumPy array.
            output_size: (width, height) in pixels.

        Returns:
            2D float32 array with shape (height, width).
        """

        self._validate_input(pixels, output_size)

        # Reject values that cannot be represented as float32.
        # This prevents silent overflow during image conversion.
        float32_max = np.finfo(np.float32).max

        if np.any(pixels > float32_max) or np.any(pixels < -float32_max):
            raise ValueError(
                "Image contains intensities outside the float32 range"
            )

        height, width = pixels.shape
        target_width, target_height = output_size

        # 1. Find the largest size that fits inside the target.
        scale = min(
            target_width / width,
            target_height / height
        )

        new_width = max(1, min(
            target_width,
            round(width * scale)
        ))
        new_height = max(1, min(
            target_height,
            round(height * scale)
        ))

        # 2. Convert to float32 before resizing.
        image = pixels.astype(np.float32, copy=True)

        # 3. Resize while preserving aspect ratio.
        if (new_width, new_height) != (width, height):

            pil_image = Image.fromarray(image, mode="F")

            # Use area-averaging when shrinking to preserve
            # small image features more sensibly than
            # nearest-neighbour sampling.
            if scale < 1:
                resampling = Image.Resampling.BOX
            else:
                resampling = Image.Resampling.BILINEAR

            resized = np.asarray(
                pil_image.resize(
                    (new_width, new_height),
                    resample=resampling
                ),
                dtype=np.float32
            ).copy()

        else:
            resized = image

        # 4. Create output canvas, initially filled with 0.
        output = np.zeros(
            (target_height, target_width),
            dtype=np.float32
        )

        # 5. Centre the resized image in the canvas.
        x_offset = (target_width - new_width) // 2
        y_offset = (target_height - new_height) // 2

        output[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = resized

        return output

    def _validate_input(
        self,
        pixels: np.ndarray,
        output_size: tuple[int, int]
    ) -> None:
        """
        Validate image and target dimensions before formatting.
        """

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if pixels.ndim != 2:
            raise ValueError(
                "ImageFormatter expects a 2D grayscale image"
            )

        if pixels.size == 0:
            raise ValueError("Image cannot be empty")

        if not (
            np.issubdtype(pixels.dtype, np.integer)
            or np.issubdtype(pixels.dtype, np.floating)
        ):
            raise TypeError(
                "Image pixels must contain real numeric values"
            )

        if not np.isfinite(pixels).all():
            raise ValueError("Image contains non-finite pixel values")

        if not isinstance(output_size, (tuple, list)):
            raise TypeError(
                "output_size must be (width, height)"
            )

        if len(output_size) != 2:
            raise ValueError(
                "output_size must contain two dimensions"
            )

        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in output_size
        ):
            raise ValueError(
                "Output dimensions must be positive integers"
            )
