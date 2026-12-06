
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PreparedImage:
    """
    Standardised image produced by the preprocessing pipeline.

    This is the common input data structure for future classifiers.

    Expected pixels:
        - 2D grayscale NumPy array
        - float32 dtype
        - finite values
        - consistent dimensions defined by PreprocessingConfig

    A PreparedImage does not contain an ion classification label.
    """

    pixels: np.ndarray
    source_id: str
    roi: tuple[int, int, int, int] | None
    preprocessing_version: str
    quality_flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """
        Validate that the prepared image meets our data contract.
        """

        if not isinstance(self.pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy array")

        if self.pixels.ndim != 2:
            raise ValueError(
                "Prepared image must be a 2D grayscale array"
            )

        if self.pixels.size == 0:
            raise ValueError("Prepared image cannot be empty")

        if self.pixels.dtype != np.float32:
            raise TypeError(
                "Prepared image pixels must have float32 dtype"
            )

        if not np.isfinite(self.pixels).all():
            raise ValueError(
                "Prepared image contains non-finite pixel values"
            )

        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError(
                "source_id must be a non-empty string"
            )

        if (
            not isinstance(self.preprocessing_version, str)
            or not self.preprocessing_version
        ):
            raise ValueError(
                "preprocessing_version must be a non-empty string"
            )

        if self.roi is not None:
            if not isinstance(self.roi, (tuple, list)) or len(self.roi) != 4:
                raise ValueError(
                    "roi must be (x, y, width, height) or None"
                )

            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                for value in self.roi
            ):
                raise ValueError("ROI values must be integers")

            x, y, width, height = self.roi

            if x < 0 or y < 0 or width <= 0 or height <= 0:
                raise ValueError("Invalid ROI coordinates or dimensions")

        if not isinstance(self.quality_flags, list):
            raise TypeError("quality_flags must be a list")

        if not all(
            isinstance(flag, str) and bool(flag)
            for flag in self.quality_flags
        ):
            raise ValueError(
                "quality_flags must contain non-empty strings"
            )

    @property
    def height(self) -> int:
        return self.pixels.shape[0]

    @property
    def width(self) -> int:
        return self.pixels.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.pixels.shape
