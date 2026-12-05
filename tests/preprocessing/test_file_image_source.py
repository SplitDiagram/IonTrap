"""All image files are generated under pytest's temporary directory."""

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
import pytest

from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.image_frame import ImageFrame


@pytest.mark.parametrize(
    "shape, dtype, suffix, mode, file_format",
    [
        ((3, 5), np.uint8, ".png", "L", "PNG"),
        ((3, 5, 3), np.uint8, ".PNG", "RGB", "PNG"),
        ((3, 5, 4), np.uint8, ".png", "RGBA", "PNG"),
        ((3, 5), np.uint16, ".tif", "I;16", "TIFF"),
        ((3, 5), np.int32, ".tiff", "I", "TIFF"),
        ((3, 5), np.float32, ".tiff", "F", "TIFF"),
    ],
)
def test_lossless_loading_preserves_pixels_and_metadata(
    tmp_path, shape, dtype, suffix, mode, file_format
):
    pixels = np.arange(np.prod(shape)).reshape(shape)
    if dtype == np.uint16:
        pixels = pixels * 4096  # Exercise values well above the 8-bit range.
    elif dtype in (np.int32, np.float32):
        pixels = pixels - 5
        if dtype == np.float32:
            pixels = pixels + 0.25
    pixels = pixels.astype(dtype)
    path = tmp_path / ("synthetic" + suffix)
    Image.fromarray(pixels).save(path)

    frame = FileImageSource().load(path)

    assert isinstance(frame, ImageFrame)
    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.pixels.dtype == pixels.dtype
    assert (frame.height, frame.width) == shape[:2]
    assert frame.channels == (shape[2] if len(shape) == 3 else 1)
    assert frame.source_id == str(path.resolve())
    assert frame.metadata == {
        "source_type": "file",
        "file_path": str(path.resolve()),
        "file_format": file_format,
        "original_mode": mode,
        "dtype": str(pixels.dtype),
        "shape": list(shape),
    }
    # The returned array must remain usable after the loader closes the file.
    frame.pixels.flat[0] = 1
    reloaded = FileImageSource().load(path)
    np.testing.assert_array_equal(reloaded.pixels, pixels)


def test_preserves_16_bit_png_values(tmp_path):
    path = tmp_path / "sixteen_bit.png"
    pixels = np.array([[0, 256, 65535], [10, 1000, 32768]], dtype=np.uint16)
    Image.fromarray(pixels).save(path)
    # Supported Pillow versions decode these as either I/int32 or I;16/uint16.
    with Image.open(path) as image:
        decoded_mode = image.mode
        decoded_dtype = np.array(image).dtype

    frame = FileImageSource().load(path)

    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.pixels.dtype == decoded_dtype
    assert frame.pixels.dtype.kind in "ui"
    assert frame.pixels.dtype.itemsize >= 2
    assert frame.metadata["original_mode"] == decoded_mode
    assert frame.metadata["dtype"] == str(decoded_dtype)
    assert frame.metadata["shape"] == [2, 3]


@pytest.mark.parametrize("suffix", [".jpg", ".jpeg", ".JPG"])
def test_loads_jpeg_without_assuming_lossless_compression(tmp_path, suffix):
    path = tmp_path / ("synthetic" + suffix)
    pixels = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    Image.fromarray(pixels).save(path)
    with Image.open(path) as image:
        expected = np.array(image)

    frame = FileImageSource().load(str(path))

    np.testing.assert_array_equal(frame.pixels, expected)
    assert frame.pixels.dtype == np.uint8
    assert frame.metadata["file_format"] == "JPEG"
    assert frame.metadata["original_mode"] == "RGB"


def test_relative_string_path_is_resolved_in_metadata(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.png"
    Image.fromarray(np.zeros((2, 3), dtype=np.uint8)).save(path)
    monkeypatch.chdir(tmp_path)

    frame = FileImageSource().load("synthetic.png")

    assert frame.source_id == str(path.resolve())
    assert frame.metadata["file_path"] == str(path.resolve())


def test_converts_palette_to_rgb_and_records_original_mode(tmp_path):
    path = tmp_path / "palette.png"
    indices = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    image = Image.fromarray(indices).convert("P")
    image.putpalette([10, 20, 30, 200, 150, 100] + [0] * 762)
    image.save(path)
    expected = np.array([[10, 20, 30], [200, 150, 100]], dtype=np.uint8)[indices]

    frame = FileImageSource().load(path)

    np.testing.assert_array_equal(frame.pixels, expected)
    assert frame.metadata["original_mode"] == "P"
    assert frame.metadata["shape"] == [2, 3, 3]


def test_applies_exif_orientation_before_recording_shape(tmp_path):
    path = tmp_path / "oriented.png"
    pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
    exif = Image.Exif()
    exif[274] = 6  # Display orientation: rotate 90 degrees clockwise.
    Image.fromarray(pixels).save(path, exif=exif)

    frame = FileImageSource().load(path)

    np.testing.assert_array_equal(frame.pixels, np.rot90(pixels, k=-1))
    assert (frame.height, frame.width) == (3, 2)
    assert frame.metadata["shape"] == [3, 2]


@pytest.mark.parametrize("dtype", [">u2", "<u2"], ids=["big-endian", "little-endian"])
def test_preserves_16_bit_tiff_values(tmp_path, dtype):
    """16-bit TIFF variants should retain their grayscale pixel values."""
    path = tmp_path / "sixteen_bit.tiff"
    pixels = np.array([[0, 256, 65535], [255, 1000, 32768]], dtype=dtype)
    Image.fromarray(pixels).save(path)

    frame = FileImageSource().load(path)

    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.pixels.dtype.kind == "u"
    assert frame.pixels.dtype.itemsize == 2


def test_preserves_explicit_little_endian_pillow_mode(tmp_path, monkeypatch):
    # TIFF decoding commonly reports little-endian pixels as I;16, so supply
    # a real Pillow I;16L image to exercise that mode explicitly.
    path = tmp_path / "little_endian.tiff"
    pixels = np.array([[0, 256, 65535], [255, 1000, 32768]], dtype="<u2")
    Image.fromarray(pixels).save(path)
    image = Image.frombytes("I;16L", (3, 2), pixels.tobytes())
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: image)

    frame = FileImageSource().load(path)

    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.pixels.dtype.kind == "u"
    assert frame.pixels.dtype.itemsize == 2
    assert frame.channels == 1
    assert frame.metadata["original_mode"] == "I;16L"


@pytest.mark.parametrize("is_directory", [False, True])
def test_rejects_missing_file_or_directory_path(tmp_path, is_directory):
    path = tmp_path / "missing.png"
    if is_directory:
        path.mkdir()

    with pytest.raises(FileNotFoundError, match="Image not found"):
        FileImageSource().load(path)


def test_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "synthetic.bmp"
    Image.fromarray(np.zeros((2, 3), dtype=np.uint8)).save(path)

    with pytest.raises(ValueError, match="Unsupported image format"):
        FileImageSource().load(path)


def test_rejects_corrupt_supported_file(tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not an image")

    with pytest.raises(UnidentifiedImageError):
        FileImageSource().load(path)


def test_directory_load_is_sorted_filtered_and_not_recursive(tmp_path):
    for name, value in [("b.png", 20), ("a.TIFF", 10)]:
        Image.fromarray(np.full((2, 3), value, dtype=np.uint8)).save(tmp_path / name)
    (tmp_path / "notes.txt").write_text("synthetic test data", encoding="utf-8")
    nested = tmp_path / "nested.png"
    nested.mkdir()
    Image.fromarray(np.zeros((2, 3), dtype=np.uint8)).save(nested / "hidden.png")

    frames = FileImageSource().load_directory(str(tmp_path))

    assert [Path(frame.source_id).name for frame in frames] == ["a.TIFF", "b.png"]
    for frame, value in zip(frames, [10, 20]):
        np.testing.assert_array_equal(
            frame.pixels, np.full((2, 3), value, dtype=np.uint8)
        )


def test_empty_directory_returns_empty_list(tmp_path):
    assert FileImageSource().load_directory(tmp_path) == []


@pytest.mark.parametrize("is_file", [False, True])
def test_rejects_missing_directory_or_file_path(tmp_path, is_file):
    path = tmp_path / "not_a_directory"
    if is_file:
        path.write_text("test", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="Directory not found"):
        FileImageSource().load_directory(path)


def test_directory_load_propagates_corrupt_image_error(tmp_path):
    (tmp_path / "corrupt.png").write_bytes(b"not an image")

    with pytest.raises(UnidentifiedImageError):
        FileImageSource().load_directory(tmp_path)
