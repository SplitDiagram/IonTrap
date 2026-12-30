
import math
import random
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .camera_adapter import (
    CameraAdapter,
    CameraCapture,
)


class SimulatedCameraAdapter(CameraAdapter):
    """
    Simulated camera using existing image files.

    Supports sequential image playback or random playback
    with an optional frame-holding interval.

    Does not simulate camera physics or experimental
    responses to trap adjustments.
    """

    SUPPORTED_EXTENSIONS = {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
        ".bmp",
        ".npy",
    }

    def __init__(
        self,
        image_directory: str | Path = "data/raw/SLSFull",
        loop: bool = False,
        *,
        random_playback: bool = False,
        hold_seconds: float = 5.0,
        seed: int | None = None,
    ) -> None:

        if type(hold_seconds) not in (int, float):
            raise TypeError("hold_seconds must be numeric")

        if not math.isfinite(hold_seconds):
            raise ValueError("hold_seconds must be finite")

        if hold_seconds < 0:
            raise ValueError(
                "hold_seconds cannot be negative"
            )

        self._directory = Path(image_directory)

        self._loop = loop
        self._random_playback = random_playback
        self._hold_seconds = float(hold_seconds)

        self._random = random.Random(seed)

        self._connected = False

        self._image_paths: list[Path] = []
        self._index = 0

        self._current_path: Path | None = None
        self._current_pixels: np.ndarray | None = None
        self._selected_at: float | None = None

    # --------------------------------------------------
    # Camera lifecycle
    # --------------------------------------------------

    def connect(self) -> None:
        """Discover available image files."""

        if self._connected:
            return

        if not self._directory.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: "
                f"{self._directory}"
            )

        paths = sorted(
            path
            for path in self._directory.iterdir()
            if path.is_file()
            and path.suffix.lower()
            in self.SUPPORTED_EXTENSIONS
        )

        if not paths:
            raise ValueError(
                f"No supported images found in "
                f"{self._directory}"
            )

        self._image_paths = paths
        self._index = 0

        self._current_path = None
        self._current_pixels = None
        self._selected_at = None

        self._connected = True

    def disconnect(self) -> None:
        """Clear the simulated camera state."""

        self._connected = False

        self._image_paths = []
        self._index = 0

        self._current_path = None
        self._current_pixels = None
        self._selected_at = None

    # --------------------------------------------------
    # Frame acquisition
    # --------------------------------------------------

    def capture_image(self) -> CameraCapture:
        """Return an original image as a camera frame."""

        if not self._connected:
            raise RuntimeError(
                "Simulated camera is not connected"
            )

        if self._random_playback:

            path, pixels = self._get_random_frame()

        else:

            path, pixels = self._get_sequential_frame()

        return CameraCapture(
            # Each capture owns an independent array.
            pixels=pixels.copy(),

            source_id=path.name,

            captured_at=datetime.now(timezone.utc),

            metadata={
                "camera_model": "Simulated camera",
                "acquisition_mode": "file_playback",
                "simulated": True,
                "source_filename": path.name,

                # Original acquisition settings are unknown.
                "exposure_us": None,
                "gain": None,

                "image_dtype": str(pixels.dtype),
                "image_shape": list(pixels.shape),
            },
        )

    # --------------------------------------------------
    # Sequential playback
    # --------------------------------------------------

    def _get_sequential_frame(
        self,
    ) -> tuple[Path, np.ndarray]:

        if self._index >= len(self._image_paths):

            if not self._loop:
                raise StopIteration(
                    "No more simulated camera images"
                )

            self._index = 0

        path = self._image_paths[self._index]

        pixels = self._load_image(path)

        # Advance only after successful loading.
        self._index += 1

        return path, pixels

    # --------------------------------------------------
    # Random playback
    # --------------------------------------------------

    def _get_random_frame(
        self,
    ) -> tuple[Path, np.ndarray]:

        now = time.monotonic()

        should_select = (
            self._current_pixels is None
            or self._selected_at is None
            or now - self._selected_at
            >= self._hold_seconds
        )

        if should_select:

            # Avoid immediately repeating the same image
            # when other images are available.
            candidates = [
                path
                for path in self._image_paths
                if path != self._current_path
            ]

            if not candidates:
                candidates = self._image_paths

            path = self._random.choice(candidates)

            pixels = self._load_image(path)

            self._current_path = path
            self._current_pixels = pixels
            self._selected_at = time.monotonic()

        return self._current_path, self._current_pixels

    # --------------------------------------------------
    # Image loading
    # --------------------------------------------------

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        """Load original pixels without normalisation."""

        if path.suffix.lower() == ".npy":

            pixels = np.load(
                path,
                allow_pickle=False,
            )

        else:

            with Image.open(path) as image:

                image = ImageOps.exif_transpose(image)

                if image.mode not in (
                    "L",
                    "RGB",
                    "RGBA",
                    "I;16",
                    "I;16B",
                    "I;16L",
                    "I",
                    "F",
                ):
                    image = image.convert("RGB")

                pixels = np.array(image)

        if pixels.ndim not in (2, 3):
            raise ValueError(
                "Image must be a 2D or 3D array"
            )

        if pixels.size == 0:
            raise ValueError("Image cannot be empty")

        if pixels.ndim == 3:

            if pixels.shape[2] not in (3, 4):
                raise ValueError(
                    "Colour images must have 3 or 4 channels"
                )

        if pixels.dtype.kind not in ("u", "i", "f"):
            raise ValueError(
                "Image must contain real numerical pixels"
            )

        if not np.all(np.isfinite(pixels)):
            raise ValueError(
                "Image contains non-finite pixel values"
            )

        return pixels
