"""ROI extraction tests use only small, synthetic NumPy arrays."""

import numpy as np
import pytest

from src.preprocessing.roi_extractor import ROIExtractor


@pytest.mark.parametrize("colour", [False, True], ids=["grayscale", "rgb"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_crop_uses_x_for_columns_and_y_for_rows(colour, dtype):
    pixels = np.arange(35).reshape(5, 7)
    expected = np.array([[9, 10, 11], [16, 17, 18]])
    if colour:
        pixels = np.stack([pixels, pixels + 50, pixels + 100], axis=-1)
        expected = np.stack([expected, expected + 50, expected + 100], axis=-1)
    pixels = pixels.astype(dtype)
    expected = expected.astype(dtype)
    if dtype == np.uint16:
        pixels *= 300  # Exercise values above 255 without overflowing uint16.
        expected *= 300
    elif dtype == np.float32:
        pixels = pixels * 0.25 - 2.5
        expected = expected * 0.25 - 2.5
    original = pixels.copy()

    result = ROIExtractor().extract(pixels, (2, 1, 3, 2))

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(pixels, original)
    assert result.shape == ((2, 3, 3) if colour else (2, 3))
    assert result.dtype == pixels.dtype == np.dtype(dtype)


@pytest.mark.parametrize("shape", [(5, 7), (5, 7, 3)])
@pytest.mark.parametrize(
    "roi",
    [
        None,
        (0, 0, 7, 5),
        (0, 0, 1, 1),
        (6, 4, 1, 1),
        (0, 1, 2, 3),
        (2, 0, 3, 2),
        (4, 1, 3, 2),
        (1, 3, 3, 2),
    ],
    ids=["none", "full", "top-left", "bottom-right", "left", "top", "right", "bottom"],
)
def test_full_image_and_boundary_crops(shape, roi):
    pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    extractor = ROIExtractor()

    assert extractor.validate_roi(shape, roi) is True
    result = extractor.extract(pixels, roi)

    if roi is None:
        expected = pixels
        expected_shape = shape
    else:
        x, y, width, height = roi
        expected = pixels[y:y + height, x:x + width]
        expected_shape = (height, width) + shape[2:]
    np.testing.assert_array_equal(result, expected)
    assert result.shape == expected_shape
    assert result.dtype == pixels.dtype
    assert not np.shares_memory(result, pixels)


@pytest.mark.parametrize("shape", [(5, 7), (5, 7, 3)])
@pytest.mark.parametrize("roi", [None, (0, 0, 7, 5), (2, 1, 3, 2)])
def test_output_mutation_cannot_change_original(shape, roi):
    pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    original = pixels.copy()

    result = ROIExtractor().extract(pixels, roi)
    assert result is not pixels
    assert not np.shares_memory(result, pixels)
    result[...] = 12345

    np.testing.assert_array_equal(pixels, original)
    pixels[...] = 0
    np.testing.assert_array_equal(result, np.full(result.shape, 12345, dtype=np.uint16))


@pytest.mark.parametrize("colour", [False, True], ids=["grayscale", "rgb"])
def test_crops_noncontiguous_read_only_input(colour):
    base = np.arange(48, dtype=np.float32).reshape(6, 8)
    if colour:
        base = np.stack([base, base + 50, base + 100], axis=-1)
    pixels = base[::2, ::2]
    original = base.copy()
    pixels.setflags(write=False)
    assert not pixels.flags.c_contiguous

    result = ROIExtractor().extract(pixels, (1, 1, 2, 2))

    np.testing.assert_array_equal(result, pixels[1:3, 1:3])
    assert result.dtype == np.float32
    assert result.flags.writeable
    assert not np.shares_memory(result, base)
    result[...] = -1.5
    np.testing.assert_array_equal(base, original)


@pytest.mark.parametrize(
    "roi, message",
    [
        ((-1, 0, 1, 1), "coordinates cannot be negative"),
        ((0, -1, 1, 1), "coordinates cannot be negative"),
        ((0, 0, 0, 1), "dimensions must be positive"),
        ((0, 0, 1, 0), "dimensions must be positive"),
        ((0, 0, -1, 1), "dimensions must be positive"),
        ((0, 0, 1, -1), "dimensions must be positive"),
        ((5, 1, 3, 2), "beyond image width"),
        ((1, 4, 2, 2), "beyond image height"),
        ((7, 0, 1, 1), "beyond image width"),
        ((0, 5, 1, 1), "beyond image height"),
        ((0, 0, 8, 5), "beyond image width"),
        ((0, 0, 7, 6), "beyond image height"),
    ],
)
def test_rejects_invalid_coordinates_and_sizes(roi, message):
    pixels = np.zeros((5, 7), dtype=np.uint8)
    extractor = ROIExtractor()

    with pytest.raises(ValueError, match=message):
        extractor.validate_roi(pixels.shape, roi)
    with pytest.raises(ValueError, match=message):
        extractor.extract(pixels, roi)


@pytest.mark.parametrize("roi", [(), (0,), (0, 0), (0, 0, 1), (0, 0, 1, 1, 1)])
def test_rejects_wrong_roi_length(roi):
    with pytest.raises(ValueError, match="ROI must contain"):
        ROIExtractor().extract(np.zeros((5, 7)), roi)


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("value", [1.5, 1.0, "1", None, True, False])
def test_rejects_non_integer_roi_values_and_booleans(position, value):
    roi = [0, 0, 2, 3]
    roi[position] = value

    with pytest.raises(ValueError, match="ROI values must be integers"):
        ROIExtractor().extract(np.zeros((5, 7, 3)), tuple(roi))


@pytest.mark.parametrize("roi", ["0123", ((0, 0), (1, 1), (2, 2), (3, 3))])
def test_rejects_malformed_roi_contents(roi):
    with pytest.raises(ValueError, match="ROI values must be integers"):
        ROIExtractor().extract(np.zeros((5, 7)), roi)


@pytest.mark.parametrize("roi", [42, 1.5, True])
def test_rejects_scalar_roi(roi):
    # Scalars are not ROI sequences; the implementation raises TypeError.
    with pytest.raises(TypeError):
        ROIExtractor().extract(np.zeros((5, 7)), roi)


@pytest.mark.parametrize("pixels", [None, [[1, 2], [3, 4]], "image", 42])
def test_rejects_non_numpy_input(pixels):
    with pytest.raises(TypeError, match="NumPy array"):
        ROIExtractor().extract(pixels, None)


@pytest.mark.parametrize("shape", [(), (7,), (2, 3, 4, 5)])
@pytest.mark.parametrize("roi", [None, (0, 0, 1, 1)])
def test_rejects_invalid_image_rank(shape, roi):
    with pytest.raises(ValueError, match="2D grayscale or 3D colour"):
        ROIExtractor().extract(np.zeros(shape), roi)


@pytest.mark.parametrize("shape", [(0, 7), (5, 0), (0, 7, 3), (5, 0, 3), (5, 7, 0)])
@pytest.mark.parametrize("roi", [None, (0, 0, 1, 1)])
def test_rejects_empty_images(shape, roi):
    with pytest.raises(ValueError):
        ROIExtractor().extract(np.zeros(shape), roi)


@pytest.mark.parametrize("shape", [(), (5,), (0, 7), (5, 0), (-1, 7), (5, -1)])
def test_validate_roi_rejects_invalid_spatial_dimensions_even_without_crop(shape):
    with pytest.raises(ValueError):
        ROIExtractor().validate_roi(shape, None)
