
import numpy as np


class ROIExtractor:
    """
    Extracts a rectangular region of interest from an image.

    ROI format:
        (x, y, width, height)

    Coordinates are measured from the top-left corner:
        x increases to the right
        y increases downwards

    If roi=None, the full image is used.

    This class does not modify the original image.
    """

    def validate_roi(
        self,
        image_shape: tuple[int, ...],
        roi: tuple[int, int, int, int] | None
    ) -> bool:
        """
        Validate that the ROI fits entirely inside the image.

        Raises ValueError for invalid ROI coordinates.
        Returns True when the ROI is valid.
        """

        if len(image_shape) < 2:
            raise ValueError("Image must have height and width")

        height, width = image_shape[:2]

        if height <= 0 or width <= 0:
            raise ValueError("Image dimensions must be positive")

        if roi is None:
            return True

        if len(roi) != 4:
            raise ValueError(
                "ROI must contain (x, y, width, height)"
            )

        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in roi
        ):
            raise ValueError("ROI values must be integers")

        x, y, roi_width, roi_height = roi

        if x < 0 or y < 0:
            raise ValueError("ROI coordinates cannot be negative")

        if roi_width <= 0 or roi_height <= 0:
            raise ValueError("ROI dimensions must be positive")

        if x + roi_width > width:
            raise ValueError("ROI extends beyond image width")

        if y + roi_height > height:
            raise ValueError("ROI extends beyond image height")

        return True

    def extract(
        self,
        pixels: np.ndarray,
        roi: tuple[int, int, int, int] | None
    ) -> np.ndarray:
        """
        Extract the requested ROI.

        Returns an independent NumPy array so changes to the
        cropped image cannot modify the original image.
        """

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if pixels.ndim not in (2, 3):
            raise ValueError(
                "Image must be 2D grayscale or 3D colour"
            )

        self.validate_roi(pixels.shape, roi)

        if roi is None:
            return pixels.copy()

        x, y, width, height = roi

        return pixels[
            y:y + height,
            x:x + width
        ].copy()
