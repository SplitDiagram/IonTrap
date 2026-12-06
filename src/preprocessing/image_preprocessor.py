
from collections.abc import Iterable

from .image_frame import ImageFrame
from .prepared_image import PreparedImage
from .preprocessing_config import PreprocessingConfig
from .roi_extractor import ROIExtractor
from .intensity_processor import IntensityProcessor
from .image_formatter import ImageFormatter


class ImagePreprocessor:
    """
    Coordinates the complete image preprocessing pipeline.

    Input:
        ImageFrame containing original pixels and metadata.

    Output:
        PreparedImage containing a standardised 2D float32 image.

    Pipeline:
        1. Convert to grayscale.
        2. Extract the configured ROI.
        3. Normalise pixel intensities.
        4. Resize and pad to the configured output dimensions.

    This class does not load images, save files or classify ions.
    """

    def __init__(
        self,
        config: PreprocessingConfig,
        roi_extractor: ROIExtractor | None = None,
        intensity_processor: IntensityProcessor | None = None,
        formatter: ImageFormatter | None = None,
    ) -> None:

        if not isinstance(config, PreprocessingConfig):
            raise TypeError(
                "config must be a PreprocessingConfig"
            )

        config.validate()

        self.config = config

        # Allow component injection for testing and extension.
        # Otherwise, create the default implementations.
        self.roi_extractor = (
            roi_extractor
            if roi_extractor is not None
            else ROIExtractor()
        )

        self.intensity_processor = (
            intensity_processor
            if intensity_processor is not None
            else IntensityProcessor()
        )

        self.formatter = (
            formatter
            if formatter is not None
            else ImageFormatter()
        )

    def process(self, frame: ImageFrame) -> PreparedImage:
        """
        Preprocess one image.

        Raises an exception if the input or processing
        configuration is invalid.

        Does not modify the original ImageFrame pixels.
        """

        if not isinstance(frame, ImageFrame):
            raise TypeError("frame must be an ImageFrame")

        # Revalidate in case the configuration was modified.
        self.config.validate()

        # Step 1: Convert to grayscale.
        grayscale = self.intensity_processor.to_grayscale(
            frame.pixels
        )

        # Step 2: Extract the trap ROI.
        cropped = self.roi_extractor.extract(
            grayscale,
            self.config.roi
        )

        # Step 3: Normalise intensities.
        normalised = self.intensity_processor.normalize(
            cropped,
            self.config
        )

        # Step 4: Resize and pad.
        formatted = self.formatter.format(
            normalised,
            self.config.output_size
        )

        # Step 5: Return the standardised data structure.
        return PreparedImage(
            pixels=formatted,
            source_id=frame.source_id,
            roi=tuple(self.config.roi) if self.config.roi is not None else None,
            preprocessing_version=self.config.preprocessing_version,
            quality_flags=[],
        )

    def process_batch(
        self,
        frames: Iterable[ImageFrame]
    ) -> list[PreparedImage]:
        """
        Process multiple images in sequence.

        Returns a list of PreparedImage objects.

        Fails immediately if an image cannot be processed.
        """

        return [
            self.process(frame)
            for frame in frames
        ]
