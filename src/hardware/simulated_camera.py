
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .camera_adapter import CameraAdapter, CameraCapture


class SimulatedCameraAdapter(CameraAdapter):
    """
    Simulates camera acquisition using saved image files.

    Each capture returns the next image in sorted order.

    Supported:
        PNG, JPEG, TIFF, BMP and NPY.

    No camera hardware or ZWO SDK is required.
    """

    SUPPORTED_EXTENSIONS = {
        ".png", ".jpg", ".jpeg",
        ".tif", ".tiff", ".bmp", ".npy",
    }

    def __init__(
        self,
        image_directory: str | Path,
        loop: bool = False,
    ) -> None:

        self._directory = Path(image_directory)
        self._loop = loop

        self._connected = False
        self._image_files: list[Path] = []
        self._index = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def remaining_images(self) -> int:
        if not self._connected:
            return 0

        return len(self._image_files) - self._index

    def connect(self) -> None:
        """
        Discover saved images and prepare acquisition.
        """

        if self._connected:
            raise RuntimeError(
                "Simulated camera is already connected"
            )

        if not self._directory.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {self._directory}"
            )

        files = sorted(
            path
            for path in self._directory.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in self.SUPPORTED_EXTENSIONS
            )
        )

        if not files:
            raise ValueError(
                "No supported images found in directory"
            )

        self._image_files = files
        self._index = 0
        self._connected = True

    def capture_image(self) -> CameraCapture:
        """
        Return the next stored image as a simulated capture.
        """

        if not self._connected:
            raise RuntimeError(
                "Camera must be connected before capture"
            )

        if self._index >= len(self._image_files):
            if not self._loop:
                raise RuntimeError(
                    "No more simulated images available"
                )

            self._index = 0

        path = self._image_files[self._index]

        # Load the image before advancing the sequence.
        pixels = self._load_image(path)

        capture = CameraCapture(
            pixels=pixels,
            source_id=path.name,
            captured_at=datetime.now(timezone.utc),
        )

        self._index += 1

        return capture

    def disconnect(self) -> None:
        """Close the simulated camera session."""

        if not self._connected:
            raise RuntimeError(
                "Simulated camera is already disconnected"
            )

        self._connected = False
        self._image_files = []
        self._index = 0

    def _load_image(self, path: Path) -> np.ndarray:
        """
        Load original pixel data without preprocessing.

        The existing ImagePreprocessor will handle
        grayscale conversion, ROI and normalisation.
        """

        if path.suffix.lower() == ".npy":
            pixels = np.load(
                path,
                allow_pickle=False,
            )
        else:
            with Image.open(path) as image:
                pixels = np.array(image)

        if pixels.ndim not in (2, 3):
            raise ValueError(
                "Camera image must be 2D or 3D"
            )

        if pixels.size == 0:
            raise ValueError(
                "Camera image cannot be empty"
            )

        if not (
            np.issubdtype(pixels.dtype, np.integer)
            or np.issubdtype(pixels.dtype, np.floating)
        ):
            raise TypeError(
                "Camera image must contain real numeric pixels"
            )

        if not np.isfinite(pixels).all():
            raise ValueError(
                "Camera image contains non-finite values"
            )

        return pixels.copy()
