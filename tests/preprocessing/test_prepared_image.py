"""PreparedImage contract tests using only synthetic NumPy arrays."""

import numpy as np
import pytest

from src.preprocessing.prepared_image import PreparedImage


@pytest.fixture
def valid_arguments():
    return {
        "pixels": np.array([[0, 0.25, 1], [0.5, 0.75, 0.125]], dtype=np.float32),
        "source_id": "synthetic-frame-001",
        "roi": None,
        "preprocessing_version": "v1",
    }


@pytest.mark.parametrize(
    "values",
    [
        [[0, 0.25, 1], [0.5, 0.75, 0.125]],
        [[-0.0, -10.5, 255], [256, 1024.25, 65535]],
        [[-np.finfo(np.float32).max, 0, np.finfo(np.float32).max]],
    ],
    ids=["normalized", "raw-intensities", "finite-float32-limits"],
)
def test_construction_preserves_pixels_without_conversion(valid_arguments, values):
    pixels = np.array(values, dtype=np.float32)
    original = pixels.copy()
    valid_arguments["pixels"] = pixels

    prepared = PreparedImage(**valid_arguments)

    assert prepared.pixels.dtype == np.float32
    assert prepared.shape == original.shape
    np.testing.assert_array_equal(prepared.pixels, original)
    np.testing.assert_array_equal(pixels, original)
    # Include bit-level preservation of finite values, such as negative zero.
    assert prepared.pixels.tobytes() == original.tobytes()
    assert pixels.tobytes() == original.tobytes()
    assert prepared.source_id == "synthetic-frame-001"
    assert prepared.preprocessing_version == "v1"


@pytest.mark.parametrize("shape", [(2, 5), (5, 2), (1, 1)])
def test_height_width_and_shape_properties(valid_arguments, shape):
    valid_arguments["pixels"] = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    prepared = PreparedImage(**valid_arguments)

    assert prepared.height == shape[0]
    assert prepared.width == shape[1]
    assert prepared.shape == shape
    assert isinstance(prepared.shape, tuple)


@pytest.mark.parametrize("name, value", [("height", 99), ("width", 99), ("shape", (99, 99))])
def test_dimension_properties_are_read_only(valid_arguments, name, value):
    prepared = PreparedImage(**valid_arguments)

    with pytest.raises(AttributeError):
        setattr(prepared, name, value)

    assert prepared.shape == (2, 3)


def test_accepts_noncontiguous_read_only_pixels_without_modifying_them(valid_arguments):
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    pixels = base[::2, ::-2]
    original = pixels.copy()
    pixels.setflags(write=False)
    assert not pixels.flags.c_contiguous
    valid_arguments["pixels"] = pixels

    prepared = PreparedImage(**valid_arguments)

    np.testing.assert_array_equal(prepared.pixels, original)
    np.testing.assert_array_equal(pixels, original)
    assert not pixels.flags.writeable
    assert prepared.pixels.dtype == np.float32


@pytest.mark.parametrize("roi", [None, (0, 0, 1, 1), (10, 20, 640, 480), [1, 2, 3, 4]])
def test_accepts_valid_roi_metadata(valid_arguments, roi):
    # ROI coordinates describe the original crop, not the resized output.
    valid_arguments["roi"] = roi

    prepared = PreparedImage(**valid_arguments)

    assert prepared.roi == roi
    assert prepared.shape == (2, 3)


def test_default_quality_flags_are_empty_and_independent(valid_arguments):
    first = PreparedImage(**valid_arguments)
    second = PreparedImage(**valid_arguments)

    assert first.quality_flags == []
    assert second.quality_flags == []
    assert first.quality_flags is not second.quality_flags

    first.quality_flags.append("low_signal")

    assert first.quality_flags == ["low_signal"]
    assert second.quality_flags == []


@pytest.mark.parametrize("flags", [[], ["low_signal"], ["low_signal", "edge_clipped"]])
def test_preserves_explicit_quality_flags(valid_arguments, flags):
    original = flags.copy()
    valid_arguments["quality_flags"] = flags

    prepared = PreparedImage(**valid_arguments)

    assert prepared.quality_flags == original
    assert flags == original


@pytest.mark.parametrize("pixels", [None, [[0, 1]], "image", 42])
def test_rejects_non_numpy_pixels(valid_arguments, pixels):
    valid_arguments["pixels"] = pixels

    with pytest.raises(TypeError, match="NumPy array"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3, 1), (2, 3, 3), (1, 2, 3, 4)])
def test_rejects_non_grayscale_dimensions(valid_arguments, shape):
    valid_arguments["pixels"] = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError, match="2D grayscale"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0)])
def test_rejects_empty_images(valid_arguments, shape):
    valid_arguments["pixels"] = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError, match="cannot be empty"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.int32, np.float16, np.float64, np.complex64, bool, object, "U3", "S3"],
)
def test_rejects_wrong_dtypes_instead_of_silently_converting(valid_arguments, dtype):
    valid_arguments["pixels"] = np.ones((2, 3), dtype=dtype)

    with pytest.raises(TypeError, match="float32 dtype"):
        PreparedImage(**valid_arguments)


def test_requires_native_byte_order_float32(valid_arguments):
    # The implemented dtype contract is native np.float32. This is portable
    # across host byte orders and matches the intensity/formatter outputs.
    swapped_float32 = np.dtype(np.float32).newbyteorder("S")
    valid_arguments["pixels"] = np.ones((2, 3), dtype=swapped_float32)

    with pytest.raises(TypeError, match="float32 dtype"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_pixels(valid_arguments, value):
    valid_arguments["pixels"][1, 2] = value

    with pytest.raises(ValueError, match="non-finite"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("name", ["source_id", "preprocessing_version"])
@pytest.mark.parametrize("value", ["", None, 42, True, ["text"], b"text"])
def test_rejects_invalid_identifying_strings(valid_arguments, name, value):
    valid_arguments[name] = value

    with pytest.raises(ValueError, match=f"{name} must be a non-empty string"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize(
    "roi",
    [(), [0, 0, 1], (0, 0, 1, 1, 1), "0011", 42, False, {}, np.array([0, 0, 1, 1])],
)
def test_rejects_malformed_roi(valid_arguments, roi):
    valid_arguments["roi"] = roi

    with pytest.raises(ValueError, match="roi must be"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("value", [1.0, 1.5, "1", None, True, False])
def test_rejects_non_integer_roi_values_and_booleans(valid_arguments, position, value):
    roi = [0, 0, 2, 3]
    roi[position] = value
    valid_arguments["roi"] = tuple(roi)

    with pytest.raises(ValueError, match="ROI values must be integers"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize(
    "roi",
    [(-1, 0, 1, 1), (0, -1, 1, 1), (0, 0, 0, 1), (0, 0, 1, 0), (0, 0, -1, 1), (0, 0, 1, -1)],
)
def test_rejects_invalid_roi_coordinates_and_dimensions(valid_arguments, roi):
    valid_arguments["roi"] = roi

    with pytest.raises(ValueError, match="Invalid ROI coordinates or dimensions"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("flags", [None, "low_signal", ("low_signal",), {"low_signal"}, 42])
def test_rejects_non_list_quality_flags(valid_arguments, flags):
    valid_arguments["quality_flags"] = flags

    with pytest.raises(TypeError, match="quality_flags must be a list"):
        PreparedImage(**valid_arguments)


@pytest.mark.parametrize("flag", ["", None, 42, True, [], {}, b"low_signal"])
def test_rejects_invalid_quality_flag_entries(valid_arguments, flag):
    valid_arguments["quality_flags"] = ["valid_warning", flag]

    with pytest.raises(ValueError, match="quality_flags must contain non-empty strings"):
        PreparedImage(**valid_arguments)
