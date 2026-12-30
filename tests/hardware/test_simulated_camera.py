"""Simulated acquisition using only synthetic files in pytest temporary directories."""

import ast
from datetime import datetime
import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, UnidentifiedImageError
import pytest

from src.hardware import camera_adapter, simulated_camera
from src.hardware.camera_adapter import CameraAdapter, CameraCapture
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.preprocessing.file_image_source import FileImageSource


@pytest.fixture
def sequence(tmp_path):
    np.save(tmp_path / "second.npy", np.full((3, 5), 1024, dtype=np.uint16))
    Image.fromarray(np.full((2, 4), 42, dtype=np.uint8)).save(tmp_path / "first.PNG")
    return tmp_path


def test_starts_disconnected_and_disconnect_is_idempotent(sequence):
    camera = SimulatedCameraAdapter(sequence)
    assert isinstance(camera, CameraAdapter)
    camera.disconnect()
    with pytest.raises(RuntimeError, match="connected"):
        camera.capture_image()


def test_sorted_discovery_and_exhaustion(sequence):
    (sequence / "ignored.txt").write_text("not an image", encoding="utf-8")
    (sequence / "directory.png").mkdir()
    camera = SimulatedCameraAdapter(str(sequence), loop=False)
    camera.connect()

    first = camera.capture_image()
    assert first.source_id == "first.PNG"
    np.testing.assert_array_equal(first.pixels, np.full((2, 4), 42))
    camera.connect()
    second = camera.capture_image()
    assert second.source_id == "second.npy"
    np.testing.assert_array_equal(second.pixels, np.full((3, 5), 1024))
    with pytest.raises(StopIteration, match="No more"):
        camera.capture_image()


def test_loop_restarts_without_reusing_mutated_pixels(sequence):
    camera = SimulatedCameraAdapter(sequence, loop=True)
    camera.connect()
    for name in ("first.PNG", "second.npy", "first.PNG", "second.npy"):
        capture = camera.capture_image()
        assert capture.source_id == name
        assert capture.pixels[0, 0] == (42 if name == "first.PNG" else 1024)
        assert isinstance(capture.captured_at, datetime)
        assert capture.captured_at.utcoffset() is not None
        capture.pixels[:] = 0


def test_disconnect_resets_and_reconnect_rediscovers_files(sequence):
    camera = SimulatedCameraAdapter(sequence)
    camera.connect()
    camera.capture_image()
    camera.disconnect()
    camera.disconnect()
    with pytest.raises(RuntimeError):
        camera.capture_image()

    np.save(sequence / "third.npy", np.ones((2, 2)))
    camera.connect()
    assert [camera.capture_image().source_id for _ in range(3)] == [
        "first.PNG", "second.npy", "third.npy",
    ]


@pytest.mark.parametrize("suffix, pixels", [
    (".png", np.array([[0, 128, 255]], dtype=np.uint8)),
    (".png", np.arange(45, dtype=np.uint8).reshape(3, 5, 3)),
    (".png", np.arange(60, dtype=np.uint8).reshape(3, 5, 4)),
    (".bmp", np.arange(15, dtype=np.uint8).reshape(3, 5)),
    (".tif", np.array([[0, 255, 256], [1024, 32768, 65535]], dtype=np.uint16)),
    (".tiff", np.array([[0, 256, 4095, 32768, 65535]], dtype=">u2")),
    (".tiff", np.array([[-100, 0, 70000]], dtype=np.int32)),
    (".tiff", np.array([[-12.5, 0, 1.25], [2, 256, 4096]], dtype=np.float32)),
    (".npy", np.array([[-0.5, 0.25, 4000.125]], dtype=np.float64)),
    (".npy", np.arange(90, dtype=">u2").reshape(5, 6, 3)),
    (".npy", np.array([[[0, 256, 4095, 65535]]], dtype=np.uint16)),
])
def test_lossless_capture_preserves_raw_shape_channels_dtype_and_values(tmp_path, suffix, pixels):
    path = tmp_path / ("raw" + suffix)
    if suffix == ".npy":
        np.save(path, pixels)
    else:
        Image.fromarray(pixels).save(path)
    camera = SimulatedCameraAdapter(tmp_path)
    camera.connect()
    capture = camera.capture_image()

    assert isinstance(capture, CameraCapture)
    assert capture.source_id == path.name
    assert capture.captured_at.utcoffset() is not None
    assert capture.pixels.dtype == pixels.dtype
    np.testing.assert_array_equal(capture.pixels, pixels)
    if suffix in FileImageSource.SUPPORTED_FORMATS:
        reference = FileImageSource().load(path)
        assert capture.pixels.dtype == reference.pixels.dtype
        np.testing.assert_array_equal(capture.pixels, reference.pixels)


def assert_matches_file_source(path, expected):
    camera = SimulatedCameraAdapter(path.parent)
    camera.connect()
    capture = camera.capture_image()
    reference = FileImageSource().load(path)
    assert capture.pixels.dtype == reference.pixels.dtype == expected.dtype
    assert capture.metadata["image_shape"] == list(expected.shape)
    np.testing.assert_array_equal(capture.pixels, expected)
    np.testing.assert_array_equal(capture.pixels, reference.pixels)


@pytest.mark.parametrize("mode,values,rgb", [
    ("CMYK", [(255, 0, 0, 0), (0, 0, 0, 255)], [[0, 255, 255], [0, 0, 0]]),
    ("LA", [(37, 0), (210, 255)], [[37, 37, 37], [210, 210, 210]]),
    ("1", [0, 255], [[0, 0, 0], [255, 255, 255]]),
    ("P", [1, 0], [[40, 50, 60], [10, 20, 30]]),
])
def test_unusual_pillow_modes_become_rgb(tmp_path, mode, values, rgb):
    path = tmp_path / ("sample.tiff" if mode == "CMYK" else "sample.png")
    image = Image.new(mode, (2, 1))
    if mode == "P":
        image.putpalette([10, 20, 30, 40, 50, 60])
    image.putdata(values)
    image.save(path)
    with Image.open(path) as stored:
        assert stored.mode == mode
    assert_matches_file_source(path, np.array([rgb], dtype=np.uint8))


@pytest.mark.parametrize("orientation", [2, 6], ids=["mirror", "clockwise"])
def test_exif_orientation_matches_file_source(tmp_path, orientation):
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    path = tmp_path / "oriented.png"
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(pixels).save(path, exif=exif)
    expected = np.fliplr(pixels) if orientation == 2 else np.rot90(pixels, k=-1)
    assert_matches_file_source(path, expected)


@pytest.mark.parametrize("suffix", [".jpg", ".JPEG"])
def test_jpeg_returns_decoded_rgb_pixels(tmp_path, suffix):
    path = tmp_path / ("colour" + suffix)
    Image.fromarray(np.arange(180, dtype=np.uint8).reshape(6, 10, 3)).save(path)
    with Image.open(path) as image:
        decoded = np.array(image)
    camera = SimulatedCameraAdapter(tmp_path)
    camera.connect()
    capture = camera.capture_image()
    assert capture.source_id == path.name
    assert capture.captured_at.utcoffset() is not None
    assert capture.pixels.dtype == np.uint8
    np.testing.assert_array_equal(capture.pixels, decoded)


@pytest.mark.parametrize("case, error", [
    ("missing", FileNotFoundError), ("empty", ValueError), ("unsupported", ValueError),
])
def test_invalid_directory_leaves_camera_disconnected(tmp_path, case, error):
    folder = tmp_path / "images"
    if case != "missing":
        folder.mkdir()
    if case == "unsupported":
        (folder / "notes.txt").touch()
    camera = SimulatedCameraAdapter(folder)
    with pytest.raises(error):
        camera.connect()
    with pytest.raises(RuntimeError):
        camera.capture_image()


@pytest.mark.parametrize("pixels, error", [
    (np.array(1), ValueError), (np.zeros(3), ValueError),
    (np.zeros((2, 3, 4, 5)), ValueError),
    (np.empty((0, 4)), ValueError), (np.empty((3, 0, 3)), ValueError),
    (np.zeros((2, 3, 1)), ValueError), (np.zeros((2, 3, 2)), ValueError),
    (np.zeros((2, 3, 5)), ValueError),
    (np.array([[1j]]), ValueError), (np.array([[True]]), ValueError),
    (np.array([["text"]]), ValueError),
    (np.array([[np.nan]]), ValueError), (np.array([[np.inf]]), ValueError),
    (np.array([[-np.inf]]), ValueError),
])
def test_invalid_npy_does_not_consume_frame(tmp_path, pixels, error):
    np.save(tmp_path / "bad.npy", pixels)
    camera = SimulatedCameraAdapter(tmp_path)
    camera.connect()
    with pytest.raises(error):
        camera.capture_image()
    np.save(tmp_path / "bad.npy", np.ones((2, 3)))
    np.testing.assert_array_equal(camera.capture_image().pixels, np.ones((2, 3)))


def test_failed_decode_retries_same_file_after_repair(sequence):
    path = sequence / "middle.png"
    path.write_bytes(b"corrupt image")
    camera = SimulatedCameraAdapter(sequence)
    camera.connect()
    assert camera.capture_image().source_id == "first.PNG"
    with pytest.raises(UnidentifiedImageError):
        camera.capture_image()

    repaired = np.arange(12, dtype=np.uint8).reshape(3, 4)
    Image.fromarray(repaired).save(path)
    capture = camera.capture_image()
    assert capture.source_id == path.name
    np.testing.assert_array_equal(capture.pixels, repaired)
    assert camera.capture_image().source_id == "second.npy"


def test_camera_modules_have_no_hardware_dependencies(sequence):
    allowed = {"abc", "dataclasses", "datetime", "pathlib", "numpy", "PIL", "camera_adapter",
               "math", "time", "random", "typing"}
    for module in (camera_adapter, simulated_camera):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.ImportFrom):
                assert node.module in allowed
            elif isinstance(node, ast.Import):
                assert all(alias.name in allowed for alias in node.names)

    expected = {sequence / "first.PNG", sequence / "second.npy"}
    real_open = open

    def open_fixture(path, *args, **kwargs):
        assert Path(path) in expected
        return real_open(path, *args, **kwargs)

    with (
        patch("os.open", side_effect=AssertionError("unexpected device access")),
        patch("socket.socket", side_effect=AssertionError("unexpected connection")),
        patch("ctypes.CDLL", side_effect=AssertionError("unexpected native driver")),
        patch("builtins.open", side_effect=open_fixture),
    ):
        camera = SimulatedCameraAdapter(sequence)
        camera.connect()
        camera.capture_image()
        camera.capture_image()
        camera.disconnect()


def test_random_hold_boundary_and_buffer_ownership(sequence, monkeypatch):
    now = 100.0
    monkeypatch.setattr(simulated_camera.time, "monotonic", lambda: now)
    camera = SimulatedCameraAdapter(sequence, random_playback=True, hold_seconds=5, seed=4)
    camera.connect()
    first = camera.capture_image()
    saved = first.pixels.copy()
    first.pixels.fill(0)
    now = 104.99
    held = camera.capture_image()
    assert held.source_id == first.source_id
    assert not np.shares_memory(first.pixels, held.pixels)
    np.testing.assert_array_equal(held.pixels, saved)
    now = 105.0
    assert camera.capture_image().source_id != first.source_id


def test_seeded_zero_hold_reselects_without_repetition(sequence, monkeypatch):
    monkeypatch.setattr(simulated_camera.time, "monotonic", lambda: 10.0)
    np.save(sequence / "third.npy", np.ones((2, 2)))

    def playback():
        camera = SimulatedCameraAdapter(sequence, random_playback=True, hold_seconds=0, seed=17)
        camera.connect()
        return [camera.capture_image().source_id for _ in range(15)]

    names = playback()
    assert names == playback()
    assert set(names) <= {"first.PNG", "second.npy", "third.npy"}
    assert all(left != right for left, right in zip(names, names[1:]))


def test_single_file_random_playback_and_metadata(tmp_path):
    pixels = np.array([[0, 1024, 65535]], dtype=np.uint16)
    Image.fromarray(pixels).save(tmp_path / "one.TiF")
    camera = SimulatedCameraAdapter(tmp_path, random_playback=True, hold_seconds=0)
    camera.connect()
    for _ in range(2):
        capture = camera.capture_image()
        np.testing.assert_array_equal(capture.pixels, pixels)
        assert capture.source_id == "one.TiF"
        assert capture.metadata["source_filename"] == capture.source_id
        assert capture.metadata["simulated"] is True
        assert capture.metadata["acquisition_mode"] == "file_playback"
        assert capture.metadata["exposure_us"] is None and capture.metadata["gain"] is None
        assert capture.metadata["image_dtype"] == "uint16"
        assert capture.metadata["image_shape"] == [1, 3]
        assert capture.captured_at.utcoffset() is not None


@pytest.mark.parametrize("value,error", [
    (True, TypeError), ("5", TypeError), (None, TypeError), (-1, ValueError),
    (float("nan"), ValueError), (float("inf"), ValueError), (-float("inf"), ValueError),
])
def test_invalid_hold_seconds(tmp_path, value, error):
    with pytest.raises(error):
        SimulatedCameraAdapter(tmp_path, random_playback=True, hold_seconds=value)
