"""Coordinator tests with synthetic arrays, injected components and temporary files."""

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.image_formatter import ImageFormatter
from src.preprocessing.image_frame import ImageFrame
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.intensity_processor import IntensityProcessor
from src.preprocessing.prepared_image import PreparedImage
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.roi_extractor import ROIExtractor


@pytest.mark.parametrize("channels", [None, 3, 4], ids=["grayscale", "rgb", "rgba"])
@pytest.mark.parametrize("mode", ["fixed", "none"])
def test_end_to_end_pixels_output_contract_and_metadata(channels, mode):
    if channels is None:
        pixels = np.array([[0, 25, 100], [50, 75, 200]], dtype=np.uint8)
        raw_expected = [[0, 25, 100], [50, 75, 200]]
        fixed_expected = [[0, 0.25, 1], [0.5, 0.75, 1]]
    else:
        pixels = np.array(
            [[[100, 0, 0], [0, 100, 0], [0, 0, 100]],
             [[100, 100, 100], [0, 0, 0], [10, 20, 30]]],
            dtype=np.uint8,
        )
        if channels == 4:
            # Alpha is intentionally ignored by the current intensity processor.
            pixels = np.concatenate(
                [pixels, np.zeros((2, 3, 1), dtype=np.uint8)], axis=-1
            )
        raw_expected = [[29.9, 58.7, 11.4], [100, 0, 18.15]]
        fixed_expected = [[0.299, 0.587, 0.114], [1, 0, 0.1815]]
    metadata = {"source_type": "synthetic", "details": {"exposure_ms": 5}}
    frame = ImageFrame(pixels, "synthetic-frame", metadata)
    original = pixels.copy()
    original_metadata = deepcopy(metadata)
    config = PreprocessingConfig(
        roi=None, output_size=(3, 4), intensity_mode=mode,
        signal_scale=100, preprocessing_version="synthetic-v2",
    )
    expected = np.zeros((4, 3), dtype=np.float32)
    expected[1:3] = fixed_expected if mode == "fixed" else raw_expected

    result = ImagePreprocessor(config).process(frame)

    assert isinstance(result, PreparedImage)
    np.testing.assert_allclose(result.pixels, expected, rtol=1e-6, atol=1e-6)
    assert result.shape == (4, 3)
    assert (result.width, result.height) == config.output_size
    assert result.pixels.dtype == np.float32
    assert np.isfinite(result.pixels).all()
    if mode == "fixed":
        assert result.pixels.min() >= 0
        assert result.pixels.max() <= 1
    assert result.source_id == frame.source_id
    assert result.roi is None
    assert result.preprocessing_version == "synthetic-v2"
    assert result.quality_flags == []
    assert frame.metadata == original_metadata
    assert not np.shares_memory(result.pixels, frame.pixels)
    np.testing.assert_array_equal(frame.pixels, original)
    result.pixels[...] = -1
    np.testing.assert_array_equal(frame.pixels, original)


def test_roi_uses_original_columns_and_rows_before_normalization_and_padding():
    pixels = np.full((5, 7), 200, dtype=np.uint16)
    pixels[1:3, 2:5] = [[10, 20, 30], [40, 50, 60]]
    config = PreprocessingConfig(
        roi=(2, 1, 3, 2), output_size=(3, 4), black_level=10, signal_scale=40
    )

    result = ImagePreprocessor(config).process(ImageFrame(pixels, "roi-test"))

    np.testing.assert_array_equal(
        result.pixels,
        [[0, 0, 0], [0, 0.25, 0.5], [0.75, 1, 1], [0, 0, 0]],
    )
    assert result.roi == (2, 1, 3, 2)
    assert result.shape == (4, 3)


def test_clipping_precedes_downsampling():
    frame = ImageFrame(np.array([[0, 200, 0, 200]] * 2, dtype=np.uint16), "shrink")
    config = PreprocessingConfig(output_size=(2, 4), signal_scale=100)

    result = ImagePreprocessor(config).process(frame)

    # Clip each bright pixel to 1, then average each 2x2 block to 0.5.
    # Averaging raw values before clipping would incorrectly produce 1.
    np.testing.assert_array_equal(result.pixels, [[0, 0], [0.5, 0.5], [0, 0], [0, 0]])


def test_enlargement_preserves_aspect_ratio_and_centres_padding():
    frame = ImageFrame(np.array([[0, 100]], dtype=np.uint8), "enlarge")
    config = PreprocessingConfig(output_size=(4, 4), signal_scale=100)

    result = ImagePreprocessor(config).process(frame)

    np.testing.assert_array_equal(
        result.pixels,
        [[0, 0, 0, 0], [0, 0.25, 0.75, 1], [0, 0.25, 0.75, 1], [0, 0, 0, 0]],
    )


def test_none_mode_preserves_signed_raw_intensities():
    pixels = np.array([[-10.5, 0, 2000.25]], dtype=np.float32)
    config = PreprocessingConfig(
        output_size=(3, 1), intensity_mode="none", black_level=100, signal_scale=2
    )

    result = ImagePreprocessor(config).process(ImageFrame(pixels, "raw"))

    np.testing.assert_array_equal(result.pixels, pixels)
    assert result.pixels.dtype == np.float32


def test_read_only_noncontiguous_source_is_not_modified():
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    pixels = base[::2, ::2]
    original = base.copy()
    pixels.setflags(write=False)
    config = PreprocessingConfig(output_size=(3, 2), intensity_mode="none")

    result = ImagePreprocessor(config).process(ImageFrame(pixels, "strided"))

    np.testing.assert_array_equal(result.pixels, pixels)
    assert not np.shares_memory(result.pixels, base)
    result.pixels[...] = -1
    np.testing.assert_array_equal(base, original)
    assert not pixels.flags.writeable


@pytest.mark.parametrize("as_generator", [False, True], ids=["list", "generator"])
def test_process_batch_preserves_order_and_produces_independent_results(as_generator):
    frames = [
        ImageFrame(np.full((2, 3), value, dtype=np.uint8), f"frame-{index}")
        for index, value in enumerate([0, 50, 100])
    ]
    batch = (frame for frame in frames) if as_generator else frames
    processor = ImagePreprocessor(PreprocessingConfig(output_size=(3, 2), signal_scale=100))

    results = processor.process_batch(batch)

    assert isinstance(results, list)
    assert [result.source_id for result in results] == [frame.source_id for frame in frames]
    for result, frame, expected in zip(results, frames, [0, 0.5, 1]):
        assert isinstance(result, PreparedImage)
        np.testing.assert_array_equal(result.pixels, np.full((2, 3), expected))
        assert result.pixels.dtype == np.float32
        assert not np.shares_memory(result.pixels, frame.pixels)
        assert result.quality_flags == []
    results[0].quality_flags.append("test_warning")
    assert results[1].quality_flags == results[2].quality_flags == []
    results[0].pixels[...] = -1
    np.testing.assert_array_equal(frames[0].pixels, np.zeros((2, 3)))
    np.testing.assert_array_equal(results[1].pixels, np.full((2, 3), 0.5))


@pytest.mark.parametrize("as_generator", [False, True])
def test_empty_batch_returns_empty_list(as_generator):
    batch = (frame for frame in []) if as_generator else []

    assert ImagePreprocessor(PreprocessingConfig()).process_batch(batch) == []


def test_batch_stops_at_first_invalid_frame_without_consuming_later_frames():
    consumed = []
    frame = ImageFrame(np.zeros((1, 1), dtype=np.float32), "valid")

    def frames():
        consumed.append("first")
        yield frame
        consumed.append("invalid")
        yield object()
        consumed.append("later")
        yield frame

    processor = ImagePreprocessor(PreprocessingConfig(output_size=(1, 1)))
    with pytest.raises(TypeError, match="frame must be an ImageFrame"):
        processor.process_batch(frames())

    assert consumed == ["first", "invalid"]


@pytest.mark.parametrize("frame", [None, np.zeros((2, 3)), {}, "image"])
def test_rejects_invalid_frame_types(frame):
    processor = ImagePreprocessor(PreprocessingConfig())

    with pytest.raises(TypeError, match="frame must be an ImageFrame"):
        processor.process(frame)


@pytest.mark.parametrize("config", [None, {}, 42, "config"])
def test_rejects_invalid_config_types(config):
    with pytest.raises(TypeError, match="config must be a PreprocessingConfig"):
        ImagePreprocessor(config)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"roi": (-1, 0, 1, 1)}, "ROI"),
        ({"output_size": (0, 2)}, "Output dimensions"),
        ({"intensity_mode": "invalid"}, "intensity_mode"),
        ({"black_level": np.inf}, "black_level"),
        ({"signal_scale": 0}, "signal_scale"),
        ({"preprocessing_version": ""}, "preprocessing_version"),
    ],
)
def test_validates_config_on_construction(settings, message):
    with pytest.raises(ValueError, match=message):
        ImagePreprocessor(PreprocessingConfig(**settings))


def test_revalidates_modified_config_before_calling_components():
    config = PreprocessingConfig()
    intensity = Mock(spec=IntensityProcessor)
    processor = ImagePreprocessor(config, intensity_processor=intensity)
    config.signal_scale = 0

    with pytest.raises(ValueError, match="signal_scale"):
        processor.process(ImageFrame(np.zeros((2, 3)), "synthetic"))

    intensity.to_grayscale.assert_not_called()


def test_valid_config_changes_apply_to_subsequent_calls():
    config = PreprocessingConfig(roi=(0, 0, 2, 1), output_size=(2, 1), signal_scale=100)
    processor = ImagePreprocessor(config)
    frame = ImageFrame(np.array([[0, 100, 200]], dtype=np.uint16), "synthetic")
    first = processor.process(frame)

    config.roi = None
    config.output_size = (3, 1)
    config.signal_scale = 200
    config.preprocessing_version = "v2"
    second = processor.process(frame)

    np.testing.assert_array_equal(first.pixels, [[0, 1]])
    np.testing.assert_array_equal(second.pixels, [[0, 0.5, 1]])
    assert first.roi == (0, 0, 2, 1)
    assert second.roi is None
    assert first.preprocessing_version == "v1"
    assert second.preprocessing_version == "v2"


def test_completed_result_keeps_original_roi_when_config_list_is_modified():
    config = PreprocessingConfig(
        roi=[0, 0, 2, 1], output_size=(2, 1), intensity_mode="none"
    )
    processor = ImagePreprocessor(config)
    frame = ImageFrame(np.array([[10, 20, 30]], dtype=np.float32), "synthetic")

    result = processor.process(frame)
    config.roi[0] = 1

    np.testing.assert_array_equal(result.pixels, [[10, 20]])
    assert tuple(result.roi) == (0, 0, 2, 1), "Later config edits changed recorded crop metadata"


@pytest.mark.parametrize(
    "roi, message", [((2, 0, 2, 1), "beyond image width"), ((0, 1, 1, 2), "beyond image height")]
)
def test_propagates_out_of_bounds_roi_errors(roi, message):
    formatter = Mock(spec=ImageFormatter)
    processor = ImagePreprocessor(PreprocessingConfig(roi=roi), formatter=formatter)
    pixels = np.arange(6, dtype=np.float32).reshape(2, 3)
    original = pixels.copy()

    with pytest.raises(ValueError, match=message):
        processor.process(ImageFrame(pixels, "synthetic"))

    formatter.format.assert_not_called()
    np.testing.assert_array_equal(pixels, original)


def test_identical_inputs_and_configuration_produce_identical_outputs():
    pixels = np.arange(7 * 9, dtype=np.uint16).reshape(7, 9) * 20
    config = PreprocessingConfig(roi=(1, 2, 5, 3), output_size=(8, 7), signal_scale=1024)
    processor = ImagePreprocessor(config)

    first = processor.process(ImageFrame(pixels, "same-source"))
    second = processor.process(ImageFrame(pixels.copy(), "same-source"))

    np.testing.assert_array_equal(first.pixels, second.pixels)
    assert first.source_id == second.source_id
    assert first.roi == second.roi
    assert first.preprocessing_version == second.preprocessing_version
    assert first.quality_flags == second.quality_flags == []
    assert not np.shares_memory(first.pixels, second.pixels)


def test_injected_components_receive_correct_values_in_pipeline_order():
    config = PreprocessingConfig(roi=(1, 1, 3, 2), output_size=(7, 5), signal_scale=100)
    frame = ImageFrame(np.zeros((4, 6, 3), dtype=np.uint8), "injected")
    grayscale = np.full((4, 6), 10, dtype=np.float32)
    cropped = np.full((2, 3), 20, dtype=np.float32)
    normalized = np.full((2, 3), 0.2, dtype=np.float32)
    formatted = np.full((5, 7), 0.2, dtype=np.float32)
    intensity = Mock(spec=IntensityProcessor)
    roi = Mock(spec=ROIExtractor)
    formatter = Mock(spec=ImageFormatter)
    intensity.to_grayscale.return_value = grayscale
    roi.extract.return_value = cropped
    intensity.normalize.return_value = normalized
    formatter.format.return_value = formatted
    calls = Mock()
    calls.attach_mock(intensity, "intensity")
    calls.attach_mock(roi, "roi")
    calls.attach_mock(formatter, "formatter")

    result = ImagePreprocessor(
        config, roi_extractor=roi, intensity_processor=intensity, formatter=formatter
    ).process(frame)

    assert [entry[0] for entry in calls.mock_calls] == [
        "intensity.to_grayscale", "roi.extract", "intensity.normalize", "formatter.format"
    ]
    np.testing.assert_array_equal(intensity.to_grayscale.call_args.args[0], frame.pixels)
    np.testing.assert_array_equal(roi.extract.call_args.args[0], grayscale)
    assert roi.extract.call_args.args[1] == config.roi
    np.testing.assert_array_equal(intensity.normalize.call_args.args[0], cropped)
    assert intensity.normalize.call_args.args[1] == config
    np.testing.assert_array_equal(formatter.format.call_args.args[0], normalized)
    assert formatter.format.call_args.args[1] == (7, 5)
    np.testing.assert_array_equal(result.pixels, formatted)
    assert result.source_id == "injected"
    assert result.quality_flags == []


def test_injected_component_errors_are_not_swallowed():
    failure = RuntimeError("synthetic formatter failure")
    formatter = Mock(spec=ImageFormatter)
    formatter.format.side_effect = failure
    processor = ImagePreprocessor(PreprocessingConfig(), formatter=formatter)

    with pytest.raises(RuntimeError) as caught:
        processor.process(ImageFrame(np.zeros((2, 3)), "synthetic"))

    assert caught.value is failure


@pytest.mark.parametrize(
    "pixels, error, message",
    [
        (np.zeros((2, 3), dtype=np.float64), TypeError, "float32"),
        (np.zeros((2, 3, 3), dtype=np.float32), ValueError, "2D grayscale"),
        (np.full((2, 3), np.nan, dtype=np.float32), ValueError, "non-finite"),
    ],
)
def test_prepared_image_validates_injected_component_output(pixels, error, message):
    formatter = Mock(spec=ImageFormatter)
    formatter.format.return_value = pixels
    processor = ImagePreprocessor(PreprocessingConfig(output_size=(3, 2)), formatter=formatter)

    with pytest.raises(error, match=message):
        processor.process(ImageFrame(np.zeros((2, 3)), "synthetic"))


@pytest.mark.parametrize("dtype, scale", [(np.uint8, 255), (np.uint16, 65535)])
def test_explicit_scale_supports_different_source_bit_depths(dtype, scale):
    pixels = np.array([[0, scale // 3, scale]], dtype=dtype)
    config = PreprocessingConfig(output_size=(3, 1), signal_scale=scale)

    result = ImagePreprocessor(config).process(ImageFrame(pixels, "synthetic-source"))

    np.testing.assert_allclose(result.pixels, [[0, 1 / 3, 1]], rtol=1e-6)
    assert result.pixels.dtype == np.float32


def test_scaling_is_explicit_and_not_inferred_from_source_metadata():
    pixels = np.array([[0, 255, 1020]], dtype=np.uint16)
    frames = [
        ImageFrame(pixels.copy(), "source-a", {"signal_scale": 255, "bit_depth": 8}),
        ImageFrame(pixels.copy(), "source-b", {"signal_scale": 65535, "bit_depth": 16}),
    ]
    processor = ImagePreprocessor(PreprocessingConfig(output_size=(3, 1), signal_scale=1020))

    for result in processor.process_batch(frames):
        np.testing.assert_array_equal(result.pixels, [[0, 0.25, 1]])


def test_default_scale_clips_high_uint16_values_without_automatic_rescaling():
    frame = ImageFrame(np.array([[0, 1024, 65535]], dtype=np.uint16), "sixteen-bit")

    result = ImagePreprocessor(PreprocessingConfig(output_size=(3, 1))).process(frame)

    np.testing.assert_array_equal(result.pixels, [[0, 1, 1]])


@pytest.mark.parametrize(
    "suffix, dtype, scale",
    [(".png", "uint8", 100), (".png", "uint16", 1024),
     (".tif", "uint16", 1024), (".tiff", ">u2", 1024)],
    ids=["png-8-bit", "png-16-bit", "tiff-16-bit", "tiff-big-endian"],
)
def test_file_source_to_prepared_image_with_synthetic_files(tmp_path, suffix, dtype, scale):
    pixels = np.zeros((4, 6), dtype=dtype)
    pixels[1:3, 2:5] = [[0, scale // 4, scale], [scale // 2, 3 * scale // 4, 2 * scale]]
    path = tmp_path / ("synthetic" + suffix)
    Image.fromarray(pixels).save(path)
    frame = FileImageSource().load(path)
    metadata = deepcopy(frame.metadata)
    config = PreprocessingConfig(
        roi=(2, 1, 3, 2), output_size=(3, 4), signal_scale=scale,
        preprocessing_version="file-test-v1",
    )

    result = ImagePreprocessor(config).process(frame)

    assert isinstance(result, PreparedImage)
    np.testing.assert_array_equal(
        result.pixels, [[0, 0, 0], [0, 0.25, 1], [0.5, 0.75, 1], [0, 0, 0]]
    )
    assert result.shape == (4, 3)
    assert result.pixels.dtype == np.float32
    assert result.source_id == str(path.resolve())
    assert result.roi == (2, 1, 3, 2)
    assert result.preprocessing_version == "file-test-v1"
    assert result.quality_flags == []
    np.testing.assert_array_equal(frame.pixels, pixels)
    assert frame.metadata == metadata
