"""Synthetic-array tests for grayscale conversion and intensity scaling."""

from functools import partial

import numpy as np
import pytest

from src.preprocessing.intensity_processor import IntensityProcessor
from src.preprocessing.preprocessing_config import PreprocessingConfig


@pytest.fixture(params=["uint8", "uint16", "float32", "float64", ">u2", ">f4"])
def grayscale_pixels(request):
    dtype = np.dtype(request.param)
    if dtype.kind == "f":
        values = [[-10.25, 0, 0.5], [1.25, 255.5, 1000.125]]
    elif dtype.itemsize == 2:
        values = [[0, 1, 255], [256, 32768, 65535]]
    else:
        values = [[0, 1, 127], [128, 200, 255]]
    return np.array(values, dtype=dtype)


@pytest.fixture(params=["to_grayscale", "normalize", "process"])
def operation(request):
    """Exercise shared input validation through each public entry point."""
    method = getattr(IntensityProcessor(), request.param)
    if request.param == "to_grayscale":
        return method
    return partial(method, config=PreprocessingConfig())


def test_grayscale_preserves_values_as_independent_float32(grayscale_pixels):
    original = grayscale_pixels.copy()

    result = IntensityProcessor().to_grayscale(grayscale_pixels)

    np.testing.assert_array_equal(result, original.astype(np.float32))
    assert result.shape == original.shape
    assert result.dtype == np.float32
    assert not np.shares_memory(result, grayscale_pixels)
    result[...] = -999
    np.testing.assert_array_equal(grayscale_pixels, original)


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", ">u2"])
def test_rgb_and_rgba_have_expected_luminance(channels, dtype):
    pixels = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
         [[255, 255, 255], [0, 0, 0], [10, 20, 30]]],
        dtype=dtype,
    )
    expected = np.array([[76.245, 149.685, 29.07], [255, 0, 18.15]])
    if np.dtype(dtype).itemsize == 2:
        pixels *= 256
        expected *= 256
    elif dtype == "float32":
        pixels /= 255
        expected /= 255
    if channels == 4:
        alpha = np.array([[0, 10, 255], [255, 0, 10]], dtype=dtype)
        pixels = np.concatenate([pixels, alpha[..., None]], axis=-1)
    original = pixels.copy()

    result = IntensityProcessor().to_grayscale(pixels)

    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-6)
    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert not np.shares_memory(result, pixels)
    result[...] = -1
    np.testing.assert_array_equal(pixels, original)


def test_alpha_does_not_scale_luminance():
    pixels = np.array([[[10, 20, 30, 0], [10, 20, 30, 255]]], dtype=np.uint8)

    result = IntensityProcessor().to_grayscale(pixels)

    np.testing.assert_allclose(result, [[18.15, 18.15]], rtol=1e-6)


@pytest.mark.parametrize(
    "black_level, signal_scale, expected",
    [
        (0, 20, [[0, 0, 0.5], [1, 1, 1]]),
        (10, 20, [[0, 0, 0], [0.5, 1, 1]]),
        (-10, 40, [[0, 0.25, 0.5], [0.75, 1, 1]]),
        (0.5, 2, [[0, 0, 1], [1, 1, 1]]),
    ],
)
def test_fixed_normalization_and_clipping(black_level, signal_scale, expected):
    pixels = np.array([[-10, 0, 10], [20, 30, 50]], dtype=np.float32)
    original = pixels.copy()
    config = PreprocessingConfig(black_level=black_level, signal_scale=signal_scale)

    result = IntensityProcessor().normalize(pixels, config)

    np.testing.assert_array_equal(result, np.array(expected, dtype=np.float32))
    np.testing.assert_array_equal(pixels, original)
    assert result.dtype == np.float32
    assert not np.shares_memory(result, pixels)


def test_fixed_normalization_subtracts_black_level_without_unsigned_wraparound():
    pixels = np.array([[0, 100, 600, 1100, 65535]], dtype=">u2")
    config = PreprocessingConfig(black_level=100, signal_scale=1000)

    result = IntensityProcessor().normalize(pixels, config)

    np.testing.assert_array_equal(result, [[0, 0, 0.5, 1, 1]])
    assert result.dtype == np.float32


@pytest.mark.parametrize("value, expected", [(0, 0), (127.5, 0.5), (255, 1)])
def test_fixed_normalization_handles_constant_single_pixel_images(value, expected):
    result = IntensityProcessor().normalize(
        np.array([[value]], dtype=np.float32), PreprocessingConfig()
    )

    np.testing.assert_array_equal(result, [[expected]])
    assert result.dtype == np.float32


def test_none_mode_preserves_raw_values_and_returns_copy(grayscale_pixels):
    original = grayscale_pixels.copy()
    config = PreprocessingConfig(intensity_mode="none", black_level=50, signal_scale=2)

    result = IntensityProcessor().normalize(grayscale_pixels, config)

    np.testing.assert_array_equal(result, original.astype(np.float32))
    assert result.dtype == np.float32
    assert result.shape == original.shape
    assert not np.shares_memory(result, grayscale_pixels)
    result[...] = -999
    np.testing.assert_array_equal(grayscale_pixels, original)


@pytest.mark.parametrize("channels", [None, 3, 4], ids=["grayscale", "rgb", "rgba"])
@pytest.mark.parametrize("mode", ["fixed", "none"])
def test_process_composes_grayscale_and_normalization(channels, mode):
    if channels is None:
        pixels = np.array([[0, 50, 100], [150, 200, 250]], dtype=np.uint16)
        raw_expected = pixels.astype(np.float32)
        fixed_expected = [[0, 0, 0.5], [1, 1, 1]]
    else:
        pixels = np.array(
            [[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
             [[255, 255, 255], [0, 0, 0], [10, 20, 30]]],
            dtype=np.uint8,
        )
        if channels == 4:
            pixels = np.concatenate(
                [pixels, np.zeros((2, 3, 1), dtype=np.uint8)], axis=-1
            )
        raw_expected = [[76.245, 149.685, 29.07], [255, 0, 18.15]]
        fixed_expected = [[0.26245, 0.99685, 0], [1, 0, 0]]
    original = pixels.copy()
    config = PreprocessingConfig(intensity_mode=mode, black_level=50, signal_scale=100)

    result = IntensityProcessor().process(pixels, config)

    expected = raw_expected if mode == "none" else fixed_expected
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-6)
    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert not np.shares_memory(result, pixels)
    result[...] = -999
    np.testing.assert_array_equal(pixels, original)


def test_accepts_noncontiguous_read_only_arrays(operation):
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    pixels = base[::2, ::2]
    original = base.copy()
    pixels.setflags(write=False)
    assert not pixels.flags.c_contiguous

    result = operation(pixels)

    assert result.shape == pixels.shape
    assert result.dtype == np.float32
    assert result.flags.writeable
    assert not np.shares_memory(result, base)
    result[...] = -1
    np.testing.assert_array_equal(base, original)


@pytest.mark.parametrize("pixels", [None, [[1, 2]], "image", 42])
def test_rejects_non_numpy_input(operation, pixels):
    with pytest.raises(TypeError, match="NumPy array"):
        operation(pixels)


@pytest.mark.parametrize("shape", [(), (3,), (1, 2, 3, 4)])
def test_rejects_invalid_image_rank(operation, shape):
    with pytest.raises(ValueError, match="2D"):
        operation(np.zeros(shape))


@pytest.mark.parametrize("shape", [(0, 3), (2, 0)])
def test_rejects_empty_grayscale_arrays(operation, shape):
    with pytest.raises(ValueError, match="cannot be empty"):
        operation(np.zeros(shape))


@pytest.mark.parametrize("shape", [(0, 3, 3), (2, 0, 4), (2, 3, 0)])
def test_rejects_empty_colour_arrays(shape):
    with pytest.raises(ValueError, match="cannot be empty"):
        IntensityProcessor().to_grayscale(np.zeros(shape))


@pytest.mark.parametrize("channels", [1, 2, 5])
def test_rejects_unsupported_channel_counts(channels):
    with pytest.raises(ValueError, match="3 or 4 channels"):
        IntensityProcessor().to_grayscale(np.zeros((2, 3, channels)))


@pytest.mark.parametrize("channels", [3, 4])
def test_normalize_requires_already_grayscale_input(channels):
    with pytest.raises(ValueError, match="2D grayscale"):
        IntensityProcessor().normalize(np.zeros((2, 3, channels)), PreprocessingConfig())


@pytest.mark.parametrize("dtype", [bool, object, "U3", "S3"])
def test_rejects_non_numeric_pixels(operation, dtype):
    with pytest.raises(TypeError, match="numeric"):
        operation(np.ones((2, 3), dtype=dtype))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_grayscale_values(operation, value):
    pixels = np.zeros((2, 3), dtype=np.float32)
    pixels[1, 2] = value

    with pytest.raises(ValueError, match="non-finite"):
        operation(pixels)


@pytest.mark.parametrize("channel", [0, 3], ids=["red", "alpha"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_colour_values_even_in_ignored_alpha(channel, value):
    pixels = np.zeros((2, 3, 4), dtype=np.float32)
    pixels[1, 2, channel] = value

    with pytest.raises(ValueError, match="non-finite"):
        IntensityProcessor().process(pixels, PreprocessingConfig())


@pytest.mark.parametrize("method", ["normalize", "process"])
@pytest.mark.parametrize(
    "settings, message",
    [
        ({"intensity_mode": "auto"}, "intensity_mode"),
        ({"black_level": np.nan}, "black_level"),
        ({"black_level": np.inf}, "black_level"),
        ({"black_level": -np.inf}, "black_level"),
        ({"signal_scale": 0}, "signal_scale"),
        ({"signal_scale": -1}, "signal_scale"),
        ({"signal_scale": np.nan}, "signal_scale"),
        ({"signal_scale": np.inf}, "signal_scale"),
        ({"signal_scale": -np.inf}, "signal_scale"),
        ({"roi": (-1, 0, 1, 1)}, "ROI"),
        ({"output_size": (0, 2)}, "Output dimensions"),
        ({"intensity_mode": "none", "signal_scale": 0}, "signal_scale"),
    ],
)
def test_rejects_invalid_config_values(method, settings, message):
    config = PreprocessingConfig(**settings)

    with pytest.raises(ValueError, match=message):
        getattr(IntensityProcessor(), method)(np.zeros((2, 3)), config)


@pytest.mark.parametrize("field", ["black_level", "signal_scale"])
@pytest.mark.parametrize("value", [None, "invalid"])
def test_rejects_non_numeric_config_levels(field, value):
    config = PreprocessingConfig(**{field: value})

    with pytest.raises(TypeError):
        IntensityProcessor().normalize(np.zeros((2, 3)), config)


@pytest.mark.parametrize(
    "black_level, signal_scale, expected",
    [(-1e40, 1e40, [[1, 1]]), (0, 1e-50, [[0, 1]])],
    ids=["large-finite-levels", "small-positive-scale"],
)
def test_fixed_scaling_with_valid_extreme_levels_stays_finite(
    black_level, signal_scale, expected
):
    config = PreprocessingConfig(black_level=black_level, signal_scale=signal_scale)
    config.validate()  # Both settings are explicitly allowed by the config.
    pixels = np.array([[0, 1]], dtype=np.float32)

    # Numerical errors must still fail the assertions, without warning noise.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = IntensityProcessor().normalize(pixels, config)

    assert np.isfinite(result).all(), "Valid fixed scaling produced NaN or Infinity"
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert result.dtype == np.float32
