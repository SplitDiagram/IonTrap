"""Synthetic tests for aspect-preserving resizing and centred zero padding."""

import numpy as np
import pytest

from src.preprocessing.image_formatter import ImageFormatter


@pytest.mark.parametrize(
    "shape, output_size, bounds",
    [
        ((2, 6), (12, 10), (3, 7, 0, 12)),
        ((6, 2), (10, 12), (0, 12, 3, 7)),
        ((3, 3), (8, 6), (0, 6, 1, 7)),
        ((3, 7), (10, 8), (2, 6, 0, 10)),
        ((7, 3), (8, 10), (0, 10, 2, 6)),
        ((2, 2), (7, 4), (0, 4, 1, 5)),
        ((2, 2), (4, 7), (1, 5, 0, 4)),
        ((2, 5), (5, 5), (1, 3, 0, 5)),
        ((8, 12), (6, 6), (1, 5, 0, 6)),
        ((1, 1), (3, 5), (1, 4, 0, 3)),
        ((3, 9), (1, 1), (0, 1, 0, 1)),
    ],
    ids=[
        "landscape", "portrait", "square", "rounded-landscape", "rounded-portrait",
        "odd-horizontal-padding", "odd-vertical-padding", "padding-only",
        "downsample", "single-pixel-input", "single-pixel-output",
    ],
)
def test_output_geometry_aspect_ratio_and_padding(shape, output_size, bounds):
    pixels = np.full(shape, 7.25, dtype=np.float32)
    target_width, target_height = output_size
    top, bottom, left, right = bounds
    expected = np.zeros((target_height, target_width), dtype=np.float32)
    expected[top:bottom, left:right] = 7.25

    result = ImageFormatter().format(pixels, output_size)

    assert result.shape == (target_height, target_width)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)

    # Check the occupied region against the ideal continuous aspect ratio.
    rows, columns = np.nonzero(result)
    content_height = int(rows.max() - rows.min() + 1)
    content_width = int(columns.max() - columns.min() + 1)
    scale = min(target_width / shape[1], target_height / shape[0])
    for actual, ideal in (
        (content_height, shape[0] * scale),
        (content_width, shape[1] * scale),
    ):
        if ideal < 1:
            assert actual == 1
        else:
            assert abs(actual - ideal) <= 0.5 + 1e-12
    assert content_width == target_width or content_height == target_height
    assert abs(left - (target_width - right)) <= 1
    assert abs(top - (target_height - bottom)) <= 1


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", ">u2", ">f4", ">f8"])
@pytest.mark.parametrize("output_size", [(3, 2), (6, 4), (1, 1)], ids=["same", "enlarge", "shrink"])
def test_real_dtypes_ranges_and_copy_independence(dtype, output_size):
    data_type = np.dtype(dtype)
    if data_type.kind == "f":
        values = [[-10.25, 0, 0.125], [1.5, 255.5, 70000.5]]
    elif data_type.itemsize == 2:
        values = [[0, 1, 255], [256, 32768, 65535]]
    else:
        values = [[0, 1, 127], [128, 200, 255]]
    pixels = np.array(values, dtype=data_type)
    original = pixels.copy()
    expected_pixels = pixels.astype(np.float32)

    result = ImageFormatter().format(pixels, output_size)

    assert result.shape == (output_size[1], output_size[0])
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= expected_pixels.min()
    assert result.max() <= expected_pixels.max()
    if output_size == (3, 2):
        np.testing.assert_array_equal(result, expected_pixels)
    elif output_size == (1, 1):
        expected_mean = expected_pixels.mean(dtype=np.float64)
        np.testing.assert_allclose(result, [[expected_mean]], rtol=1e-6, atol=1e-6)
    else:
        # Bilinear enlargement retains corner values, including values >255.
        np.testing.assert_array_equal(result[[0, -1], [0, -1]], expected_pixels[[0, -1], [0, -1]])
    np.testing.assert_array_equal(pixels, original)
    assert not np.shares_memory(result, pixels)
    result[...] = -999
    np.testing.assert_array_equal(pixels, original)


def test_padding_without_resizing_preserves_pixel_positions():
    pixels = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

    result = ImageFormatter().format(pixels, (3, 5))

    np.testing.assert_array_equal(
        result,
        [[0, 0, 0], [1, 2, 3], [4, 5, 6], [0, 0, 0], [0, 0, 0]],
    )


def test_downsampling_averages_pixel_blocks():
    pixels = np.arange(16, dtype=np.float32).reshape(4, 4)

    result = ImageFormatter().format(pixels, (2, 2))

    np.testing.assert_array_equal(result, [[2.5, 4.5], [10.5, 12.5]])


def test_downsampling_retains_contribution_of_a_small_bright_feature():
    pixels = np.zeros((4, 4), dtype=np.float32)
    pixels[0, 0] = 1

    result = ImageFormatter().format(pixels, (2, 2))

    np.testing.assert_array_equal(result, [[0.25, 0], [0, 0]])


def test_enlargement_uses_bilinear_interpolation():
    pixels = np.array([[0, 100]], dtype=np.float32)

    result = ImageFormatter().format(pixels, (4, 2))

    np.testing.assert_array_equal(result, [[0, 25, 75, 100], [0, 25, 75, 100]])


@pytest.mark.parametrize("value", [-5.5, 0, 0.25, 65535])
def test_constant_intensities_are_preserved_without_normalization(value):
    pixels = np.full((3, 5), value, dtype=np.float32)
    expected = np.zeros((10, 10), dtype=np.float32)
    expected[2:8] = value

    result = ImageFormatter().format(pixels, (10, 10))

    np.testing.assert_array_equal(result, expected)


def test_handles_noncontiguous_read_only_input():
    base = np.arange(80, dtype=np.float32).reshape(8, 10)
    pixels = base[::2, ::-2]
    original = base.copy()
    pixels.setflags(write=False)
    assert not pixels.flags.c_contiguous
    formatter = ImageFormatter()

    result = formatter.format(pixels, (10, 8))
    reference = formatter.format(pixels.copy(), (10, 8))

    np.testing.assert_array_equal(result, reference)
    assert result.flags.writeable
    assert not np.shares_memory(result, base)
    result[...] = -1
    np.testing.assert_array_equal(base, original)


@pytest.mark.parametrize("output_size", [(10, 20), (40, 30), (17, 13)])
def test_identical_inputs_and_configuration_produce_identical_outputs(output_size):
    pixels = np.arange(13 * 17, dtype=np.float32).reshape(13, 17) / 16
    formatter = ImageFormatter()

    first = formatter.format(pixels, output_size)
    second = formatter.format(pixels, output_size)

    np.testing.assert_array_equal(first, second)
    assert not np.shares_memory(first, second)


@pytest.mark.parametrize(
    "shape, output_size, bounds",
    [
        ((1, 16384), (32, 32), (15, 16, 0, 32)),
        ((16384, 1), (32, 32), (0, 32, 15, 16)),
        ((1024, 2048), (64, 64), (16, 48, 0, 64)),
        ((1, 1), (1024, 512), (0, 512, 256, 768)),
    ],
    ids=["very-wide", "very-tall", "large-input", "large-output"],
)
def test_extreme_dimensions_with_bounded_memory(shape, output_size, bounds):
    # Largest input is 8 MiB; largest output is 2 MiB.
    pixels = np.full(shape, 0.75, dtype=np.float32)
    expected = np.zeros((output_size[1], output_size[0]), dtype=np.float32)
    top, bottom, left, right = bounds
    expected[top:bottom, left:right] = 0.75

    result = ImageFormatter().format(pixels, output_size)

    assert result.shape == expected.shape
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("pixels", [None, [[1, 2]], "image", 42])
def test_rejects_non_numpy_input(pixels):
    with pytest.raises(TypeError, match="NumPy array"):
        ImageFormatter().format(pixels, (4, 3))


@pytest.mark.parametrize("shape", [(), (3,), (2, 3, 3), (2, 3, 1), (1, 2, 3, 4)])
def test_rejects_unsupported_dimensions(shape):
    with pytest.raises(ValueError, match="2D grayscale"):
        ImageFormatter().format(np.zeros(shape), (4, 3))


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0)])
def test_rejects_empty_arrays(shape):
    with pytest.raises(ValueError, match="cannot be empty"):
        ImageFormatter().format(np.zeros(shape), (4, 3))


@pytest.mark.parametrize("dtype", [bool, object, "U3", "S3", np.complex64, np.complex128])
def test_rejects_complex_and_non_numeric_data(dtype):
    with pytest.raises(TypeError, match="real numeric"):
        ImageFormatter().format(np.ones((2, 3), dtype=dtype), (4, 3))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_pixels(value):
    pixels = np.zeros((2, 3), dtype=np.float64)
    pixels[1, 2] = value

    with pytest.raises(ValueError, match="non-finite"):
        ImageFormatter().format(pixels, (4, 3))


@pytest.mark.parametrize("output_size", [None, 42, 3.5, "3,2", np.array([3, 2]), {3, 2}])
def test_rejects_invalid_output_size_containers(output_size):
    with pytest.raises(TypeError, match="output_size"):
        ImageFormatter().format(np.zeros((2, 3)), output_size)


@pytest.mark.parametrize("output_size", [(), [], (3,), (3, 2, 1)])
def test_rejects_wrong_number_of_output_dimensions(output_size):
    with pytest.raises(ValueError, match="two dimensions"):
        ImageFormatter().format(np.zeros((2, 3)), output_size)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, False, "2", None])
def test_rejects_invalid_output_dimension_values(position, value):
    output_size = [4, 3]
    output_size[position] = value

    with pytest.raises(ValueError, match="positive integers"):
        ImageFormatter().format(np.zeros((2, 3)), tuple(output_size))


def test_accepts_list_output_size():
    pixels = np.arange(6, dtype=np.float32).reshape(2, 3)

    result = ImageFormatter().format(pixels, [3, 2])

    np.testing.assert_array_equal(result, pixels)
    assert result.shape == (2, 3)


@pytest.mark.parametrize("value", [1e40, -1e40])
def test_rejects_finite_pixels_that_overflow_float32(value):
    """Reject unrepresentable intensities instead of emitting infinite pixels."""
    pixels = np.array([[value]], dtype=np.float64)
    assert np.isfinite(pixels).all()

    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError):
            ImageFormatter().format(pixels, (1, 1))
