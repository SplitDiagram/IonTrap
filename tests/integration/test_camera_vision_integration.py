"""Display and analyse the same synthetic frame independently."""

from copy import deepcopy

import numpy as np
from PIL import Image
import pytest

from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.classification_system.feature_extraction.image_features import ImageFeatures
from src.hardware.camera_adapter import CameraCapture
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.services.image_display_processor import ImageDisplayProcessor
from src.services.vision_service import VisionService
from src.automation.experiment_controller import ExperimentController
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.hardware.simulated_trap import SimulatedTrapAdapter


@pytest.mark.parametrize("kind", ["gray", "rgb", "rgba", "uint16"])
def test_display_does_not_change_analysis(tmp_path, kind):
    rows, columns = np.indices((40, 48))
    pixels = (10 + (rows + columns) % 9).astype(np.uint8)
    pixels[15:20, 20:25] = 180
    scale = 255
    if kind in ("rgb", "rgba"):
        planes = [pixels, pixels // 2, pixels // 3]
        if kind == "rgba":
            planes.append(np.full_like(pixels, 255))
        pixels = np.stack(planes, axis=-1)
    if kind == "uint16":
        pixels = pixels.astype(np.uint16) * 16
        scale = 4095
    Image.fromarray(pixels).save(tmp_path / "sample.tiff")
    camera = SimulatedCameraAdapter(tmp_path, loop=True)
    camera.connect()
    capture = camera.capture_image()
    saved = capture.pixels.copy()
    metadata = deepcopy(capture.metadata)
    np.testing.assert_array_equal(saved, pixels)
    config = PreprocessingConfig(roi=(8, 4, 32, 32), output_size=(32, 32), signal_scale=scale)
    service = VisionService(ImagePreprocessor(config), ImageFeatureExtractor(FeatureExtractionConfig()))
    before = service.analyze(capture)
    vector = before.to_vector()
    displays = [ImageDisplayProcessor.stretch(capture.pixels, low, high)
                for low, high in [(0, scale), (0, scale / 2), (scale / 8, scale)]]
    assert all(not np.array_equal(left, right)
               for left, right in zip(displays, displays[1:]))
    counts, _ = ImageDisplayProcessor.histogram(capture.pixels)
    assert counts.sum() == 40 * 48
    after = service.analyze(capture)
    assert isinstance(after, ImageFeatures)
    assert vector.shape == (13,) and vector.dtype == np.float32
    np.testing.assert_array_equal(vector, after.to_vector())
    assert after.feature_version == before.feature_version
    assert after.quality_flags == before.quality_flags
    assert capture.metadata == metadata and capture.pixels.dtype == saved.dtype
    np.testing.assert_array_equal(capture.pixels, saved)
    repeat = camera.capture_image()
    assert isinstance(repeat, CameraCapture) and not np.shares_memory(repeat.pixels, capture.pixels)
    np.testing.assert_array_equal(service.analyze(repeat).to_vector(), vector)
    camera.disconnect()


def test_controller_camera_capture_and_roi(tmp_path):
    pixels = np.zeros((32, 48), dtype=np.uint8)
    pixels[:, 24:] = 80
    np.save(tmp_path / "split.npy", pixels)
    controller = ExperimentController(SimulatedTrapAdapter(), SimulatedCameraAdapter(tmp_path))
    controller.connect_camera()
    capture = controller.capture_image()
    controller.disconnect_camera()
    assert isinstance(capture, CameraCapture) and capture.metadata["simulated"] is True
    assert capture.source_id == "split.npy" and not controller.camera_connected
    for left, scale, expected in [(0, 100, 0), (24, 100, 0.8), (24, 200, 0.4)]:
        config = PreprocessingConfig(roi=(left, 0, 24, 32), output_size=(24, 32), signal_scale=scale)
        service = VisionService(ImagePreprocessor(config), ImageFeatureExtractor(FeatureExtractionConfig()))
        assert service.analyze(capture).background.level == pytest.approx(expected)
