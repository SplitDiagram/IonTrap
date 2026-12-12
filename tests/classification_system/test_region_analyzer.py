"""Synthetic checks of thresholding, 8-connectivity and accepted-region statistics."""

from dataclasses import replace

import numpy as np
import pytest

from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_features import BackgroundStats, RegionStats
from src.classification_system.feature_extraction.region_analyzer import RegionAnalyzer


@pytest.fixture
def analyzer():
    return RegionAnalyzer()


@pytest.fixture
def config():
    return FeatureExtractionConfig(threshold_k=2, min_region_area=3)


@pytest.fixture
def separated_image():
    pixels = np.full((8, 10), 2.0)
    pixels[1, 1:4] = [6, 7, 8]  # Area 3, background-corrected signal 15.
    pixels[1, 7] = 100  # Rejected singleton.
    pixels[5:7, 6:8] = 10  # Area 4, signal 32.
    pixels[7, :2] = 99  # Rejected area 2, spatially separated from both regions.
    return pixels


@pytest.mark.parametrize("level", [0.0, 0.5, -2.0])
def test_uniform_background_has_no_detections(analyzer, config, level):
    stats, diagnostics = analyzer.analyze_with_diagnostics(np.full((4, 6), level), BackgroundStats(level, 0), config)
    assert stats == RegionStats(0, 0, 0, 0)
    assert not diagnostics["candidate_mask"].any()
    assert not diagnostics["accepted_mask"].any()
    assert not diagnostics["labels"].any()
    assert diagnostics["zero_noise"] is True
    assert diagnostics["rejected_region_count"] == 0


def test_one_region_touching_image_boundary(analyzer, config):
    pixels = np.zeros((5, 6))
    pixels[:2, :3] = 10
    stats = analyzer.analyze(pixels, BackgroundStats(0, 1), config)
    assert stats == RegionStats(1, 6, 6, 60)


def test_separated_regions_area_filtering_signal_and_consecutive_labels(analyzer, config, separated_image):
    stats, diagnostics = analyzer.analyze_with_diagnostics(separated_image, BackgroundStats(2, 1), config)
    assert stats == RegionStats(2, 4, 7, 47)
    assert diagnostics["threshold"] == 4.0
    assert diagnostics["rejected_region_count"] == 2
    assert np.count_nonzero(diagnostics["candidate_mask"]) == 10
    expected = np.zeros(separated_image.shape, dtype=np.int32)
    expected[1, 1:4] = 1
    expected[5:7, 6:8] = 2  # Initial label 3 must be remapped after rejecting label 2.
    np.testing.assert_array_equal(diagnostics["labels"], expected)
    np.testing.assert_array_equal(diagnostics["accepted_mask"], expected > 0)
    assert diagnostics["candidate_mask"][1, 7]
    assert not diagnostics["accepted_mask"][1, 7]
    assert diagnostics["labels"][7, 0] == 0


@pytest.mark.parametrize("minimum, expected", [
    (3, RegionStats(2, 4, 7, 47)), (4, RegionStats(1, 4, 4, 32)), (5, RegionStats(0, 0, 0, 0)),
])
def test_minimum_area_is_inclusive(analyzer, config, separated_image, minimum, expected):
    stats = analyzer.analyze(separated_image, BackgroundStats(2, 1), replace(config, min_region_area=minimum))
    assert stats == expected


def test_diagonal_pixels_are_eight_connected(analyzer, config):
    pixels = np.eye(5) * 10
    stats, diagnostics = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(0, 1), config)
    assert stats == RegionStats(1, 5, 5, 50)
    np.testing.assert_array_equal(diagnostics["labels"], np.eye(5, dtype=np.int32))


def test_calculated_threshold_is_strict_and_signal_subtracts_background_not_threshold(analyzer, config):
    pixels = np.array([[3.0, 3.5, 4.0], [3.5, 4.0, 3.0]])
    config = replace(config, threshold_k=3, min_region_area=1)
    stats, diagnostics = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(2, 0.5), config)
    assert diagnostics["threshold"] == 3.5
    np.testing.assert_array_equal(diagnostics["candidate_mask"], [[False, False, True], [False, True, False]])
    assert stats == RegionStats(1, 2, 2, 4.0)


def test_float_just_above_threshold_is_accepted(analyzer, config):
    pixels = np.array([[4, np.nextafter(4.0, np.inf)]])
    stats, diagnostics = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(2, 1), replace(config, min_region_area=1))
    assert stats.region_count == stats.total_bright_area == 1
    np.testing.assert_array_equal(diagnostics["candidate_mask"], [[False, True]])


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", ">u2", ">f4", ">f8"])
def test_dtype_support_diagnostics_and_method_consistency(analyzer, config, separated_image, dtype):
    pixels = separated_image.astype(dtype)
    before = pixels.copy()
    stats, diagnostics = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(2, 1), config)
    assert stats == analyzer.analyze(pixels, BackgroundStats(2, 1), config) == RegionStats(2, 4, 7, 47)
    assert type(diagnostics["threshold"]) is float
    assert type(diagnostics["rejected_region_count"]) is int
    assert diagnostics["zero_noise"] is False
    for name, dtype in (("candidate_mask", np.bool_), ("accepted_mask", np.bool_), ("labels", np.int32)):
        assert diagnostics[name].shape == pixels.shape
        assert diagnostics[name].dtype == dtype
        assert not np.shares_memory(pixels, diagnostics[name])
    np.testing.assert_array_equal(pixels, before)
    assert pixels.dtype == before.dtype


def test_uint16_signal_preserves_values_above_255(analyzer, config):
    assert analyzer.analyze(np.full((2, 2), 1024, dtype=np.uint16), BackgroundStats(512, 1), config) == RegionStats(1, 4, 4, 2048)


@pytest.mark.parametrize("layout", ["readonly", "transposed", "sliced"])
def test_determinism_and_independence_of_diagnostics(analyzer, config, separated_image, layout):
    pixels = separated_image
    if layout == "readonly":
        pixels.setflags(write=False)
    elif layout == "transposed":
        pixels = pixels.T
    else:
        pixels = pixels[:, ::-1]
    before = pixels.copy()
    first, a = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(2, 1), config)
    second, b = analyzer.analyze_with_diagnostics(pixels, BackgroundStats(2, 1), config)
    assert first == second
    for key in ("candidate_mask", "accepted_mask", "labels"):
        np.testing.assert_array_equal(a[key], b[key])
        assert not np.shares_memory(a[key], b[key])
        a[key][:] = 0
    np.testing.assert_array_equal(pixels, before)
    assert b["accepted_mask"].any()


@pytest.mark.parametrize("image, error", [
    (None, TypeError), ([[1, 2]], TypeError), ("image", TypeError),
    (np.array(1), ValueError), (np.ones(3), ValueError), (np.ones((2, 3, 3)), ValueError),
    (np.ones((1, 2, 3, 4)), ValueError), (np.empty((0, 3)), ValueError), (np.empty((3, 0)), ValueError),
    (np.ones((2, 2), dtype=bool), TypeError), (np.ones((2, 2), dtype=complex), TypeError),
    (np.array([["bad"]]), TypeError), (np.array([[1]], dtype=object), TypeError),
    (np.array([[np.nan]]), ValueError), (np.array([[np.inf]]), ValueError), (np.array([[-np.inf]]), ValueError),
])
def test_invalid_images_are_rejected(analyzer, config, image, error):
    with pytest.raises(error):
        analyzer.analyze(image, BackgroundStats(0, 1), config)


@pytest.mark.parametrize("background", [None, {}, (0, 1), 1])
def test_invalid_background_objects(analyzer, config, background):
    with pytest.raises(TypeError, match="BackgroundStats"):
        analyzer.analyze(np.ones((2, 2)), background, config)


@pytest.mark.parametrize("config", [None, {}, "median_mad"])
def test_invalid_configuration_objects(analyzer, config):
    with pytest.raises(TypeError, match="FeatureExtractionConfig"):
        analyzer.analyze(np.ones((2, 2)), BackgroundStats(0, 1), config)


@pytest.mark.parametrize("changes, error", [
    ({"threshold_k": 0}, ValueError), ({"threshold_k": float("nan")}, TypeError),
    ({"min_region_area": 0}, ValueError), ({"min_region_area": True}, TypeError),
    ({"gaussian_sigma": -1}, ValueError),
])
def test_configuration_is_validated_each_call(analyzer, config, changes, error):
    with pytest.raises(error):
        analyzer.analyze(np.ones((2, 2)), BackgroundStats(0, 1), replace(config, **changes))


@pytest.mark.parametrize("noise, error", [(-1.0, ValueError), (True, TypeError)])
def test_mutated_invalid_background_is_rejected(analyzer, config, noise, error):
    background = BackgroundStats(0, 1)
    background.noise = noise  # Public dataclass fields are mutable after construction.
    with pytest.raises(error):
        analyzer.analyze(np.ones((2, 2)), background, config)


def test_nonfinite_calculated_threshold_is_rejected(analyzer, config):
    with pytest.raises(ValueError, match="threshold must be finite"):
        analyzer.analyze(np.ones((2, 2)), BackgroundStats(1e308, 1e308), config)


@pytest.mark.parametrize("noise", [1.0, 1e100])
def test_threshold_above_normalised_range_produces_no_regions(analyzer, config, noise):
    assert analyzer.analyze(np.array([[0, 0.5, 1.0]]), BackgroundStats(0, noise), config) == RegionStats(0, 0, 0, 0)


def test_zero_mad_nonuniform_image_keeps_only_pixels_strictly_above_median(analyzer, config):
    pixels = np.zeros((7, 7))
    pixels[2:4, 2:4] = 1
    background = BackgroundEstimator().estimate(pixels, config)
    stats, diagnostics = analyzer.analyze_with_diagnostics(pixels, background, config)
    assert stats == RegionStats(1, 4, 4, 4)
    assert diagnostics["zero_noise"] and diagnostics["threshold"] == 0


def test_touching_bright_regions_merge_without_resolving_individual_features(analyzer, config):
    pixels = np.zeros((8, 12))
    pixels[2:5, 1:4] = pixels[2:5, 7:10] = 5
    assert analyzer.analyze(pixels, BackgroundStats(0, 1), config).region_count == 2
    pixels[3, 4:7] = 3  # A bridge above threshold joins both structures.
    assert analyzer.analyze(pixels, BackgroundStats(0, 1), config).region_count == 1


def test_broad_diffuse_signal_is_kept_as_a_large_region(analyzer, config):
    y, x = np.indices((64, 64))
    pixels = 10 + 3 * np.exp(-((x-32)**2 + (y-32)**2)/(2*20**2))
    stats = analyzer.analyze(pixels, BackgroundStats(10, 1), config)
    assert stats.region_count == 1
    assert stats.largest_region_area > 500  # Minimum-area filtering has no upper size limit.


def test_noisy_gradient_can_be_a_large_candidate_without_a_discrete_spot(analyzer, config):
    pixels = np.tile(np.linspace(0, 1, 64), (64, 1))
    pixels += np.random.default_rng(123).normal(0, 0.005, pixels.shape)
    stats = analyzer.analyze(pixels, BackgroundStats(0.1, 0.05), config)
    assert stats.largest_region_area > 2000


def test_analyzer_does_not_apply_configured_smoothing(analyzer, config, separated_image):
    background = BackgroundStats(2, 1)
    assert analyzer.analyze(separated_image, background, replace(config, gaussian_sigma=0)) == analyzer.analyze(
        separated_image, background, replace(config, gaussian_sigma=3),
    )
