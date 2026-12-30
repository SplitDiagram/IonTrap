"""Stretch channels independently, but count each spatial pixel once by luminance."""

import numpy as np
import pytest

from src.services.image_display_processor import ImageDisplayProcessor as Display


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_stretch_clips_rounds_and_preserves_source(dtype):
    scale = 100 if dtype == np.uint16 else 1
    pixels = np.array([[0, 10, 35, 60, 85, 110, 120]], dtype=dtype) * scale
    saved = pixels.copy()
    display = Display.stretch(pixels, 10 * scale, 110 * scale)
    assert display.dtype == np.uint8
    np.testing.assert_array_equal(display, [[0, 0, 64, 128, 191, 255, 255]])
    assert not np.shares_memory(display, pixels)
    display.fill(0)
    assert pixels.dtype == saved.dtype
    np.testing.assert_array_equal(pixels, saved)


def test_constant_and_fractional_bounds():
    pixels = np.full((2, 3), 0.25)
    assert np.all(Display.stretch(pixels, 0, 0.5) == 128)
    assert np.all(Display.stretch(pixels, 0.25, 1) == 0)


@pytest.mark.parametrize("channels", [3, 4])
def test_colour_channels_and_luminance(channels):
    pixels = np.array([[[100, 0, 0, 255], [0, 100, 0, 0], [0, 0, 100, 50]]],
                      dtype=np.uint8)[:, :, :channels]
    saved = pixels.copy()
    display = Display.stretch(pixels, 0, 100)
    np.testing.assert_array_equal(display, [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]])
    assert not np.shares_memory(display, pixels)
    counts, edges = Display.histogram(pixels, bins=4)
    np.testing.assert_array_equal(counts, [1, 1, 0, 1])
    np.testing.assert_allclose(edges[[0, -1]], [11.4, 58.7])
    np.testing.assert_array_equal(pixels, saved)


@pytest.mark.parametrize("lower,upper,error", [
    (0, 0, ValueError), (10, 9, ValueError), (float("nan"), 1, ValueError),
    (0, float("inf"), ValueError), (-float("inf"), 1, ValueError),
    (-1e308, 1e308, ValueError), (False, 1, TypeError), (0, True, TypeError),
    ("0", 1, TypeError), (0, None, TypeError),
])
def test_invalid_bounds(lower, upper, error):
    with pytest.raises(error):
        Display.stretch(np.zeros((2, 2)), lower, upper)


@pytest.mark.parametrize("image", [
    np.array(1), np.zeros(3), np.zeros((1, 2, 3, 4)), np.empty((2, 0)),
    np.zeros((2, 3, 1)), np.zeros((2, 3, 5)), np.array([[1j]]), np.array([["a"]]),
    np.array([[True]]), np.array([[np.nan]]), np.array([[np.inf]]), np.array([[-np.inf]]),
])
def test_invalid_images(image):
    with pytest.raises(ValueError):
        Display.stretch(image, 0, 1)
    with pytest.raises(ValueError):
        Display.histogram(image)


def test_array_required():
    with pytest.raises(TypeError):
        Display.stretch([[1]], 0, 1)
    with pytest.raises(TypeError):
        Display.histogram([[1]])


@pytest.mark.parametrize("bins", [1, 4, 256])
def test_histogram(bins):
    pixels = np.array([[0, 0, 1], [2, 2, 3]], dtype=np.uint16)
    saved = pixels.copy()
    counts, edges = Display.histogram(pixels, bins=bins)
    assert counts.shape == (bins,) and edges.shape == (bins + 1,)
    assert counts.sum() == pixels.size
    if bins == 4:
        np.testing.assert_array_equal(counts, [2, 1, 2, 1])
    np.testing.assert_array_equal(pixels, saved)


def test_constant_histogram():
    counts, edges = Display.histogram(np.full((4, 5), 1024))
    assert counts.max() == counts.sum() == 20
    assert edges[0] < 1024 < edges[-1]


@pytest.mark.parametrize("bins", [0, -2, 1.5, True, None, "8"])
def test_invalid_bins(bins):
    with pytest.raises(ValueError):
        Display.histogram(np.ones((1, 2)), bins)
