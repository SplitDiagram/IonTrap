
from copy import deepcopy

from ..hardware.camera_adapter import CameraCapture

from ..preprocessing.image_frame import ImageFrame
from ..preprocessing.image_preprocessor import (
    ImagePreprocessor,
)

from ..classification_system.feature_extraction.image_feature_extractor import (
    ImageFeatureExtractor,
)

from ..classification_system.feature_extraction.image_features import (
    ImageFeatures,
)


class VisionService:
    """
    Connects camera captures to the existing vision pipeline.

    Performs preprocessing and feature extraction on
    original camera pixels.

    Does not perform display processing, classification,
    database logging or hardware control.
    """

    def __init__(
        self,
        preprocessor: ImagePreprocessor,
        feature_extractor: ImageFeatureExtractor,
    ) -> None:

        self._preprocessor = preprocessor

        self._feature_extractor = feature_extractor

    def analyze(
        self,
        capture: CameraCapture,
    ) -> ImageFeatures:
        """
        Extract experimental evidence from a camera frame.

        The original camera capture remains unchanged.
        """

        if not isinstance(capture, CameraCapture):
            raise TypeError(
                "capture must be a CameraCapture"
            )

        metadata = deepcopy(capture.metadata)

        metadata["captured_at"] = (
            capture.captured_at.isoformat()
        )

        frame = ImageFrame(
            pixels=capture.pixels.copy(),
            source_id=capture.source_id,
            metadata=metadata,
        )

        prepared_image = (
            self._preprocessor.process(frame)
        )

        features = self._feature_extractor.extract(
            prepared_image
        )

        return features
