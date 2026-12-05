"""ImageFrame tests use only small, synthetic pixel arrays."""

import numpy as np
import pytest

from src.preprocessing.image_frame import ImageFrame


@pytest.mark.parametrize(
    "shape, channels",
    [((3, 5), 1), ((3, 5, 3), 3), ((3, 5, 4), 4), ((1, 1), 1)],
)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32, np.float32, np.float64])
def test_preserves_pixels_dtype_and_dimensions(shape, channels, dtype):
    pixels = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    expected = pixels.copy()

    frame = ImageFrame(pixels=pixels, source_id="synthetic")

    assert frame.pixels is pixels
    np.testing.assert_array_equal(frame.pixels, expected)
    assert frame.pixels.dtype == dtype
    assert (frame.height, frame.width) == shape[:2]
    assert frame.channels == channels
    assert frame.source_id == "synthetic"


def test_preserves_supplied_metadata():
    metadata = {"exposure_ms": 12.5, "nested": {"synthetic": True}}
    frame = ImageFrame(np.zeros((2, 3)), "synthetic", metadata)

    assert frame.metadata == metadata


def test_default_metadata_is_independent_for_each_frame():
    first = ImageFrame(np.zeros((2, 3)), "first")
    second = ImageFrame(np.zeros((2, 3)), "second")

    first.metadata["note"] = "first only"

    assert second.metadata == {}


def test_accepts_noncontiguous_arrays_and_finite_values_outside_byte_range():
    pixels = np.array([[-10.5, 0, 65535.5], [1, 2, 3]])[:, ::2]
    assert not pixels.flags.c_contiguous

    frame = ImageFrame(pixels, "synthetic")

    np.testing.assert_array_equal(frame.pixels, pixels)
    assert (frame.height, frame.width) == (2, 2)


@pytest.mark.parametrize("pixels", [None, [[1, 2]], "image", 42])
def test_rejects_non_numpy_pixels(pixels):
    with pytest.raises(TypeError, match="NumPy array"):
        ImageFrame(pixels, "synthetic")


@pytest.mark.parametrize("shape", [(), (3,), (1, 2, 3, 4)])
def test_rejects_invalid_dimensions(shape):
    with pytest.raises(ValueError, match="2D grayscale or 3D colour"):
        ImageFrame(np.zeros(shape), "synthetic")


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 2, 3), (2, 0, 4), (2, 3, 0)])
def test_rejects_empty_arrays(shape):
    with pytest.raises(ValueError, match="cannot be empty"):
        ImageFrame(np.zeros(shape), "synthetic")


@pytest.mark.parametrize("channels", [1, 2, 5])
def test_rejects_invalid_colour_channel_counts(channels):
    with pytest.raises(ValueError, match="3 or 4 channels"):
        ImageFrame(np.zeros((2, 3, channels)), "synthetic")


@pytest.mark.parametrize("dtype", [bool, object, "U3", "S3"])
def test_rejects_non_numeric_dtypes(dtype):
    with pytest.raises(TypeError, match="numeric values"):
        ImageFrame(np.ones((2, 3), dtype=dtype), "synthetic")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 3)])
def test_rejects_non_finite_pixels(value, shape):
    pixels = np.zeros(shape)
    pixels.flat[-1] = value

    with pytest.raises(ValueError, match="non-finite"):
        ImageFrame(pixels, "synthetic")


def test_rejects_empty_source_id():
    with pytest.raises(ValueError, match="source_id cannot be empty"):
        ImageFrame(np.zeros((2, 3)), "")
