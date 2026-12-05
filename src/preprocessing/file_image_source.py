
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .image_frame import ImageFrame


class FileImageSource:
    """
    Loads saved image files and converts them into ImageFrame objects.
    """

    SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    def load(self, path: str | Path) -> ImageFrame:
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported image format: {path.suffix}"
            )

        with Image.open(path) as image:
            original_mode = image.mode
            original_format = image.format

            # Apply orientation metadata, if present.
            image = ImageOps.exif_transpose(image)

            # Convert unusual display modes into RGB.
            # Preserve grayscale and 16-bit/float images.
            if image.mode not in (
                "L", "RGB", "RGBA", "I;16", "I;16B", "I;16L", "I", "F"
            ):
                image = image.convert("RGB")

            pixels = np.array(image, copy=True)  #main 

        metadata = {
            "source_type": "file",
            "file_path": str(path.resolve()),
            "file_format": original_format,
            "original_mode": original_mode,
            "dtype": str(pixels.dtype),
            "shape": list(pixels.shape),
        }

        return ImageFrame(
            pixels=pixels,
            source_id=str(path.resolve()),
            metadata=metadata,
        )

    def load_directory(self, directory: str | Path) -> list[ImageFrame]:
        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Directory not found: {directory}"
            )

        frames = []

        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_FORMATS:
                frames.append(self.load(path))

        return frames
