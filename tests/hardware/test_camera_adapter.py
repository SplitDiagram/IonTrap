"""Camera interface checks using a single synthetic frame."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import numpy as np
import pytest

from src.hardware.camera_adapter import CameraAdapter, CameraCapture


def test_camera_adapter_requires_all_three_operations():
    assert CameraAdapter.__abstractmethods__ == {"connect", "capture_image", "disconnect"}
    with pytest.raises(TypeError):
        CameraAdapter()


def test_complete_adapter_can_return_a_capture():
    class StubCamera(CameraAdapter):
        def connect(self):
            pass

        def capture_image(self):
            return CameraCapture(np.zeros((2, 3), dtype=np.uint8), "stub", datetime.now(timezone.utc))

        def disconnect(self):
            pass

    camera = StubCamera()
    camera.connect()
    assert isinstance(camera.capture_image(), CameraCapture)
    camera.disconnect()


def test_capture_preserves_raw_pixels_and_metadata():
    pixels = np.array([[0, 256, 65535], [1, 1024, 32768]], dtype=np.uint16)
    timestamp = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    capture = CameraCapture(pixels=pixels, source_id="frame-01", captured_at=timestamp)

    np.testing.assert_array_equal(capture.pixels, pixels)
    assert capture.pixels.dtype == np.uint16
    assert capture.source_id == "frame-01"
    assert capture.captured_at == timestamp


def test_incomplete_camera_is_abstract():
    class MissingCapture(CameraAdapter):
        def connect(self):
            pass

        def disconnect(self):
            pass

    with pytest.raises(TypeError):
        MissingCapture()


def test_optional_metadata_and_frozen_fields():
    args = (np.zeros((2, 2)), "demo", datetime.now(timezone.utc))
    first = CameraCapture(*args)
    second = CameraCapture(*args)
    first.metadata["gain"] = 2
    assert second.metadata == {}
    explicit = CameraCapture(*args, metadata={"exposure_us": 12})
    assert explicit.metadata == {"exposure_us": 12}
    with pytest.raises(FrozenInstanceError):
        explicit.source_id = "changed"
