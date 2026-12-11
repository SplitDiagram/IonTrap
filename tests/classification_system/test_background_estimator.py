"""Synthetic median/MAD tests, including limits of a global background model."""

import numpy as np
import pytest

from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_features import (
    BackgroundStats, ImageFeatures, RegionStats, SpotStats,
)
from src.preprocessing.prepared_image import PreparedImage
from src.preprocessing.preprocessing_config import PreprocessingConfig


@pytest.fixture
def estimator():
    return BackgroundEstimator()


@pytest.fixture
def config():
    return FeatureExtractionConfig()


@pytest.mark.parametrize("level", [0.0, -5.25, 0.5, 65535.0])
def test_uniform_image_has_exact_level_and_zero_noise(estimator, config, level):
    result = estimator.estimate(np.full((7, 11), level), config)

    assert result == BackgroundStats(level, 0.0)
    assert type(result.level) is float
    assert type(result.noise) is float


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (3, 5), (128, 256)])
def test_different_image_sizes(estimator, config, shape):
    assert estimator.estimate(np.full(shape, 12), config) == BackgroundStats(12.0, 0.0)


@pytest.mark.parametrize(
    "values, level, mad",
    [
        ([[1, 2, 3], [4, 5, 6]], 3.5, 1.5),
        ([[0, 0, 1, 2, 4, 8]], 1.5, 1.5),
        ([[-5, -1, 0, 1, 8]], 0.0, 1.0),
        ([[0, 0, 65535, 65535]], 32767.5, 32767.5),
    ],
)
def test_known_medians_and_scaled_mads(estimator, config, values, level, mad):
    result = estimator.estimate(np.array(values), config)

    assert result.level == level
    # Independent reference factor, rather than reading the implementation constant.
    assert result.noise == pytest.approx(1.4826 * mad, rel=1e-14)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", ">u2", ">f4", ">f8"])
def test_real_numeric_dtypes_and_python_float_outputs(estimator, config, dtype):
    pixels = np.array([[0, 50, 100], [150, 200, 250]], dtype=dtype)
    original = pixels.copy()

    result = estimator.estimate(pixels, config)

    assert isinstance(result, BackgroundStats)
    assert type(result.level) is type(result.noise) is float
    assert result.level == 125.0
    assert result.noise == pytest.approx(111.195)
    np.testing.assert_array_equal(pixels, original)
    assert pixels.dtype == original.dtype


def test_uint16_values_above_255_are_not_clipped(estimator, config):
    result = estimator.estimate(np.array([[0, 1024, 2048, 4096]], dtype=np.uint16), config)

    assert result.level == 1536
    assert result.noise == pytest.approx(1.4826 * 1024)


def test_gaussian_background_recovers_level_and_noise(estimator, config):
    pixels = np.random.default_rng(123).normal(100.0, 3.0, size=(256, 256))

    result = estimator.estimate(pixels, config)

    assert result.level == pytest.approx(100.0, abs=0.1)
    assert result.noise == pytest.approx(3.0, abs=0.1)


@pytest.mark.parametrize("centres", [[(128, 128)], [(48, 48), (128, 128), (200, 180)]])
def test_small_bright_gaussian_spots_leave_background_representative(estimator, config, centres):
    pixels = np.random.default_rng(456).normal(100.0, 3.0, size=(256, 256))
    y, x = np.indices(pixels.shape)
    for cy, cx in centres:
        pixels += 200 * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 2.5**2))

    result = estimator.estimate(pixels, config)

    assert result.level == pytest.approx(100.0, abs=0.15)
    assert result.noise == pytest.approx(3.0, abs=0.15)


def test_spatial_gradient_is_counted_as_noise_even_without_random_noise(estimator, config):
    pixels = np.tile(np.arange(101, dtype=np.float64), (21, 1))

    result = estimator.estimate(pixels, config)

    assert result.level == 50.0
    assert result.noise == pytest.approx(1.4826 * 25)
    # This is spatial structure, not a measurement of stochastic camera noise.


def test_large_diffuse_region_biases_global_background_estimate(estimator, config):
    y, x = np.indices((129, 129))
    pixels = 10 + 20 * np.exp(-((x - 64)**2 + (y - 64)**2) / (2 * 60**2))

    result = estimator.estimate(pixels, config)

    assert result.level > 18  # The underlying constant background is only 10.
    assert result.noise > 2  # Smooth diffuse signal contributes to the MAD.


@pytest.mark.parametrize(
    "values, level",
    [([[0, 0, 0, 4, 9]], 0.0), ([[10, 100, 100, 100]], 100.0)],
)
def test_nonuniform_pixels_can_have_zero_mad(estimator, config, values, level):
    result = estimator.estimate(np.array(values), config)

    assert result == BackgroundStats(level, 0.0)
    # A repeated majority value can hide either sparse signal or the true background.


def test_preprocessing_zero_padding_can_dominate_estimate(estimator, config):
    pixels = np.pad(np.full((2, 2), 0.5, dtype=np.float32), 3)

    assert estimator.estimate(pixels, config) == BackgroundStats(0.0, 0.0)


@pytest.mark.parametrize("layout", ["normal", "transposed", "sliced", "readonly"])
def test_input_is_unchanged_and_repeated_estimates_are_identical(estimator, config, layout):
    original = np.arange(80, dtype=np.float64).reshape(8, 10)
    pixels = original
    if layout == "transposed":
        pixels = pixels.T
    elif layout == "sliced":
        pixels = pixels[::2, ::-2]
    elif layout == "readonly":
        pixels.setflags(write=False)
    before = original.copy()
    strides, writable = pixels.strides, pixels.flags.writeable

    first = estimator.estimate(pixels, config)
    second = estimator.estimate(pixels, config)

    assert first == second
    assert first is not second
    np.testing.assert_array_equal(original, before)
    assert (pixels.strides, pixels.flags.writeable) == (strides, writable)


@pytest.mark.parametrize("image", [None, [[1, 2]], "image", 3])
def test_rejects_non_arrays(estimator, config, image):
    with pytest.raises(TypeError, match="NumPy array"):
        estimator.estimate(image, config)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3, 1), (2, 3, 3), (1, 2, 3, 4)])
def test_rejects_wrong_dimensions(estimator, config, shape):
    with pytest.raises(ValueError, match="2D grayscale"):
        estimator.estimate(np.zeros(shape), config)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_rejects_empty_arrays(estimator, config, shape):
    with pytest.raises(ValueError, match="empty"):
        estimator.estimate(np.empty(shape), config)


@pytest.mark.parametrize("dtype", [bool, complex, str, object, "datetime64[D]"])
def test_rejects_non_real_numeric_dtypes(estimator, config, dtype):
    with pytest.raises(TypeError, match="real numeric"):
        estimator.estimate(np.array([[1, 2]], dtype=dtype), config)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_pixels(estimator, config, value):
    with pytest.raises(ValueError, match="non-finite"):
        estimator.estimate(np.array([[1.0, value]]), config)


@pytest.mark.parametrize("config", [None, {}, "median_mad", PreprocessingConfig()])
def test_rejects_invalid_config_types(estimator, config):
    with pytest.raises(TypeError, match="FeatureExtractionConfig"):
        estimator.estimate(np.ones((2, 2)), config)


@pytest.mark.parametrize("method", ["mean_std", "", None, True])
def test_rejects_unsupported_background_methods(estimator, method):
    config = FeatureExtractionConfig(background_method=method)

    with pytest.raises(ValueError, match="background_method"):
        estimator.estimate(np.ones((2, 2)), config)


def test_configuration_is_revalidated_on_each_call(estimator, config):
    estimator.estimate(np.ones((2, 2)), config)
    config.threshold_k = 0

    with pytest.raises(ValueError, match="threshold_k"):
        estimator.estimate(np.ones((2, 2)), config)


def test_unrelated_valid_settings_do_not_change_background_estimate(estimator, config):
    pixels = np.arange(12).reshape(3, 4)
    custom = FeatureExtractionConfig(
        threshold_k=6, gaussian_sigma=2, enable_blob_detection=False, enable_gaussian_fit=True,
    )

    assert estimator.estimate(pixels, custom) == estimator.estimate(pixels, config)


def test_prepared_pixels_and_result_dataclasses_are_compatible(estimator, config):
    prepared = PreparedImage(
        pixels=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        source_id="synthetic", roi=None, preprocessing_version="v1",
    )
    stats = estimator.estimate(prepared.pixels, config)
    features = ImageFeatures(
        source_id=prepared.source_id, background=stats,
        regions=RegionStats(0, 0, 0, 0), spots=SpotStats(0, 0, 0, 0), signal_to_noise=0,
        feature_version=config.feature_version,
    )

    assert features.to_dict()["background_level"] == stats.level
    assert features.to_dict()["background_noise"] == stats.noise
    np.testing.assert_array_equal(
        features.to_vector()[:2], np.array([stats.level, stats.noise], dtype=np.float32),
    )
