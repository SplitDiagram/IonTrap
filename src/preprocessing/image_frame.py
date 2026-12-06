
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ImageFrame:
    """
    Original image pixels and associated source information.

    This object is independent of whether the image came from
    a saved file or a live camera.
    """

    pixels: np.ndarray
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if self.pixels.ndim not in (2, 3):
            raise ValueError(
                "Image must be a 2D grayscale or 3D colour array"
            )

        if self.pixels.size == 0:
            raise ValueError("Image cannot be empty")

        if self.pixels.ndim == 3 and self.pixels.shape[2] not in (3, 4):
            raise ValueError(
                "Colour images must have 3 or 4 channels"
            )

        if not np.issubdtype(self.pixels.dtype, np.number):
            raise TypeError("Image pixels must contain numeric values")

        if not np.isfinite(self.pixels).all():
            raise ValueError("Image contains non-finite pixel values")

        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("source_id must be a non-empty string")

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def channels(self) -> int:
        if self.pixels.ndim == 2:
            return 1
        return self.pixels.shape[2]
