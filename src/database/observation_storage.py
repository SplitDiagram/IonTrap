
from pathlib import Path

import numpy as np


class ObservationStorage:
    """
    Stores original camera frames as NumPy files.

    Images are stored relative to an experiment directory.
    No resizing, normalisation or display processing
    is performed.
    """

    def __init__(
        self,
        root_directory: str | Path,
    ) -> None:

        self._root = Path(root_directory).resolve()

        self._image_directory = (
            self._root / "observations"
        )

        self._image_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    @property
    def root_directory(self) -> Path:
        return self._root

    # --------------------------------------------------
    # Save an observation
    # --------------------------------------------------

    def save(
        self,
        observation_id: str,
        pixels: np.ndarray,
    ) -> str:
        """
        Save the original image.

        Returns its path relative to the experiment directory.

        Existing observations are never overwritten.
        """

        self._validate_image(pixels)

        if not isinstance(observation_id, str):
            raise TypeError(
                "observation_id must be a string"
            )

        if (
            not observation_id
            or not observation_id.isascii()
            or not observation_id.isalnum()
        ):
            raise ValueError(
                "Invalid observation identifier"
            )

        relative_path = (
            f"observations/{observation_id}.npy"
        )

        path = self._resolve_path(relative_path)

        # Exclusive creation prevents accidental overwriting.
        # If the file already exists, open() raises an error.
        file = path.open("xb")

        try:

            with file:

                np.save(
                    file,
                    pixels,
                    allow_pickle=False,
                )

        except BaseException:

            # Remove incomplete files if saving fails.
            path.unlink(missing_ok=True)

            raise

        return relative_path

    # --------------------------------------------------
    # Load an observation
    # --------------------------------------------------

    def load(
        self,
        image_path: str,
    ) -> np.ndarray:
        """Retrieve an original stored image."""

        path = self._resolve_path(image_path)

        pixels = np.load(
            path,
            allow_pickle=False,
        )

        self._validate_image(pixels)

        return pixels

    # --------------------------------------------------
    # Failed-write cleanup
    # --------------------------------------------------

    def remove(
        self,
        image_path: str,
    ) -> None:
        """
        Remove an image following a failed recording.

        Intended for logger rollback cleanup, not routine
        deletion of successfully recorded observations.
        """

        path = self._resolve_path(image_path)

        path.unlink(missing_ok=True)

    # --------------------------------------------------
    # Internal validation
    # --------------------------------------------------

    def _resolve_path(
        self,
        image_path: str,
    ) -> Path:
        """Ensure image paths remain inside our storage directory."""

        if not isinstance(image_path, str):
            raise TypeError(
                "image_path must be a string"
            )

        relative_path = Path(image_path)

        if relative_path.is_absolute():
            raise ValueError(
                "Image paths must be relative"
            )

        path = (
            self._root / relative_path
        ).resolve()

        if (
            path.parent != self._image_directory
            or path.suffix.lower() != ".npy"
        ):
            raise ValueError(
                "Invalid observation image path"
            )

        return path

    @staticmethod
    def _validate_image(
        pixels: np.ndarray,
    ) -> None:

        if not isinstance(pixels, np.ndarray):
            raise TypeError(
                "pixels must be a NumPy array"
            )

        if pixels.ndim not in (2, 3):
            raise ValueError(
                "Image must be a 2D or 3D array"
            )

        if pixels.size == 0:
            raise ValueError(
                "Image cannot be empty"
            )

        if pixels.ndim == 3:
            if pixels.shape[2] not in (3, 4):
                raise ValueError(
                    "Colour images require 3 or 4 channels"
                )

        if pixels.dtype.kind not in ("u", "i", "f"):
            raise ValueError(
                "Image must contain real numerical pixels"
            )

        if not np.all(np.isfinite(pixels)):
            raise ValueError(
                "Image contains non-finite pixel values"
            )
