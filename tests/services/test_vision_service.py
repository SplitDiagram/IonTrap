"""Verify delegation and isolation at the camera-to-analysis boundary."""

from copy import deepcopy
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.classification_system.feature_extraction.image_features import ImageFeatures
from src.hardware.camera_adapter import CameraCapture
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.services.image_display_processor import ImageDisplayProcessor
from src.services.vision_service import VisionService
from src.preprocessing.image_frame import ImageFrame


@pytest.fixture
def capture():
    return CameraCapture(np.arange(480, dtype=np.uint16).reshape(20, 24), "sample",
                         datetime(2026, 1, 1, tzinfo=timezone.utc), {"nested": {"shape": [20, 24]}})


def test_frame_conversion_and_delegation(capture):
    pixels = capture.pixels.copy()
    metadata = deepcopy(capture.metadata)
    preprocessor = Mock(spec=ImagePreprocessor)
    extractor = Mock(spec=ImageFeatureExtractor)
    result = VisionService(preprocessor, extractor).analyze(capture)
    preprocessor.process.assert_called_once()
    frame, = preprocessor.process.call_args.args
    assert isinstance(frame, ImageFrame) and frame.source_id == capture.source_id
    assert frame.metadata == {**metadata, "captured_at": capture.captured_at.isoformat()}
    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.pixels.dtype == pixels.dtype
    frame.pixels.fill(0)
    frame.metadata["nested"]["shape"].clear()
    np.testing.assert_array_equal(capture.pixels, pixels)
    assert capture.metadata == metadata
    extractor.extract.assert_called_once_with(preprocessor.process.return_value)
    assert result is extractor.extract.return_value


@pytest.mark.parametrize("mode,divisor", [("fixed", 512), ("none", 1)])
def test_real_roi_and_features_without_display(capture, mode, divisor):
    config = PreprocessingConfig(roi=(3, 2, 16, 12), output_size=(16, 12),
                                 intensity_mode=mode, signal_scale=512)
    extractor = ImageFeatureExtractor(FeatureExtractionConfig(feature_version="synthetic"))
    service = VisionService(ImagePreprocessor(config), extractor)
    with patch.object(extractor, "extract", wraps=extractor.extract) as extract, \
            patch.object(ImageDisplayProcessor, "stretch", side_effect=AssertionError):
        result = service.analyze(capture)
    prepared, = extract.call_args.args
    assert prepared.roi == config.roi
    np.testing.assert_allclose(prepared.pixels, capture.pixels[2:14, 3:19] / divisor)
    assert type(result) is ImageFeatures
    assert result.source_id == capture.source_id and result.feature_version == "synthetic"
    assert isinstance(result.quality_flags, list)
    assert result.to_vector().shape == (13,)
    assert not hasattr(result, "predicted_label")


def test_invalid_capture():
    with pytest.raises(TypeError, match="CameraCapture"):
        VisionService(Mock(), Mock()).analyze(np.ones((2, 3)))


@pytest.mark.parametrize("stage", ["preprocess", "extract"])
def test_pipeline_exceptions_propagate(capture, stage):
    preprocessor = Mock(spec=ImagePreprocessor)
    extractor = Mock(spec=ImageFeatureExtractor)
    method = preprocessor.process if stage == "preprocess" else extractor.extract
    error = ValueError("synthetic failure")
    method.side_effect = error
    with pytest.raises(ValueError) as caught:
        VisionService(preprocessor, extractor).analyze(capture)
    assert caught.value is error
    if stage == "preprocess":
        extractor.extract.assert_not_called()
