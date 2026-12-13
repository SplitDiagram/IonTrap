"""Synthetic checks of candidate features, not physical ion counts."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from src.classification_system.feature_extraction import spot_analyzer as module
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_features import BackgroundStats, SpotStats
from src.classification_system.feature_extraction.spot_analyzer import SpotAnalyzer


def gaussian(shape=(65, 79), centre=(27, 43), sigma=3, amplitude=0.8, baseline=0.1):
    y, x = np.indices(shape)
    return baseline + amplitude * np.exp(-((y-centre[0])**2 + (x-centre[1])**2)/(2*sigma**2))


@pytest.fixture
def analyzer():
    return SpotAnalyzer()


@pytest.fixture
def config():
    return FeatureExtractionConfig(blob_min_sigma=1, blob_max_sigma=6)


@pytest.mark.parametrize("level", [0.0, 0.5, -2.0])
def test_uniform_images_have_no_features(analyzer, config, level):
    image = np.full((15, 17), level)
    stats, diagnostics = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(level, 0), config)
    assert stats == SpotStats(0, 0, 0, 0)
    assert diagnostics["peaks"] == diagnostics["blobs"] == []
    assert diagnostics["gaussian_fit_success"] is False


@pytest.mark.parametrize("sigma,amplitude", [(1, 0.2), (3, 0.8), (5, 3.0)])
def test_gaussian_position_scale_strength_and_stats(analyzer, config, sigma, amplitude):
    image = gaussian(sigma=sigma, amplitude=amplitude)
    stats, diagnostics = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), config)
    assert stats.peak_count == stats.blob_count == 1
    assert diagnostics["peaks"][0][:2] == (27, 43)  # (y, x), deliberately nonsquare.
    assert diagnostics["blobs"][0][:2] == (27, 43)
    assert abs(diagnostics["blobs"][0][2] - sigma) <= 1
    assert stats.max_peak_prominence == diagnostics["peaks"][0][2] > 0
    assert stats.largest_blob_sigma == diagnostics["blobs"][0][2]
    assert stats == SpotStats(**asdict(stats)) == analyzer.analyze(image, image, BackgroundStats(0.1, 0), config)


def test_separated_spots_have_known_coordinates(analyzer, config):
    centres = [(15, 17), (45, 60)]
    image = sum(gaussian(centre=c, sigma=2, baseline=0) for c in centres) + 0.1
    _, diagnostics = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), config)
    assert {p[:2] for p in diagnostics["peaks"]} == set(centres)
    assert {b[:2] for b in diagnostics["blobs"]} == set(centres)


@pytest.mark.parametrize("separation,expected_peaks", [(2, 1), (10, 2)])
def test_overlapping_spots_need_not_resolve_and_coarse_blobs_can_disagree(analyzer, config, separation, expected_peaks):
    image = sum(gaussian(centre=(27, 35+d), baseline=0) for d in (-separation/2, separation/2)) + 0.1
    stats, diagnostics = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), config)
    assert stats.peak_count == expected_peaks
    if separation == 2:
        assert stats.blob_count == 1
    else:
        # Position-only suppression can keep an additional coarse-scale response
        # between two fine-scale blobs. This is a limitation, not an ion count.
        assert any(b[:2] == (27, 35) and b[2] == 6 for b in diagnostics["blobs"])


def test_dim_spot_on_seeded_gaussian_noise_is_localised(analyzer, config):
    image = gaussian(shape=(80, 90), centre=(35, 51), sigma=2, amplitude=0.15)
    image += np.random.default_rng(104).normal(0, 0.01, image.shape)
    background = BackgroundEstimator().estimate(image, config)
    smooth = ndimage.gaussian_filter(image, 1)
    _, diagnostics = analyzer.analyze_with_diagnostics(image, smooth, background, config)
    for name in ("peaks", "blobs"):
        assert any(abs(p[0]-35) <= 1 and abs(p[1]-51) <= 1 for p in diagnostics[name])


def test_prominence_is_local_median_contrast_and_boundary_is_inclusive(analyzer, config):
    image = np.full((11, 13), 2.0)
    image[5, 7] = 5.0
    config = replace(config, min_peak_distance=1, min_peak_prominence=3, enable_blob_detection=False)
    stats, diag = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(2, 0), config)
    assert diag["peaks"] == [(5, 7, 3.0)]
    assert stats.max_peak_prominence == 3
    assert analyzer.analyze(image, image, BackgroundStats(2, 0), replace(config, min_peak_prominence=3.01)).peak_count == 0


def test_peak_distance_does_not_change_local_baseline_or_prominence(analyzer, config):
    image = gaussian(sigma=5)
    prominences = []
    for distance in (2, 6):
        cfg = replace(config, min_peak_distance=distance, min_peak_prominence=0, enable_blob_detection=False)
        peaks = analyzer._detect_peaks(image, BackgroundStats(0.1, 0), cfg)
        half_window = cfg.peak_baseline_window // 2
        window = image[27-half_window:28+half_window, 43-half_window:44+half_window]
        assert len(peaks) == 1 and peaks[0][:2] == (27, 43)
        assert peaks[0][2] == pytest.approx(image[27, 43] - np.median(window))
        prominences.append(peaks[0][2])
    assert prominences[1] == prominences[0]


def test_baseline_window_changes_peak_contrast_without_changing_blobs(analyzer, config):
    image = gaussian(sigma=5)
    background = BackgroundStats(0.1, 0)
    results = []
    for size in (5, 13):
        cfg = replace(config, peak_baseline_window=size, min_peak_prominence=0)
        stats, diagnostics = analyzer.analyze_with_diagnostics(image, image, background, cfg)
        half = size // 2
        expected = image[27, 43] - np.median(image[27-half:28+half, 43-half:44+half])
        assert diagnostics["peaks"][0][:2] == (27, 43)
        assert stats.max_peak_prominence == pytest.approx(expected)
        results.append((stats, diagnostics))
    assert results[1][0].max_peak_prominence > results[0][0].max_peak_prominence
    assert results[0][1]["blobs"] == results[1][1]["blobs"] != []


def test_one_pixel_baseline_window_is_valid_and_only_removes_peaks(analyzer, config):
    image = gaussian()
    stats, diag = analyzer.analyze_with_diagnostics(
        image, image, BackgroundStats(0.1, 0), replace(config, peak_baseline_window=1),
    )
    assert stats.peak_count == 0 and diag["peaks"] == []
    assert stats.blob_count == 1  # Pixel minus its own median has zero contrast.


def test_peak_prominence_threshold_does_not_change_log_detections(analyzer, config):
    image = gaussian()
    background = BackgroundStats(0.1, 0)
    low_stats, low = analyzer.analyze_with_diagnostics(image, image, background, config)
    high_stats, high = analyzer.analyze_with_diagnostics(
        image, image, background, replace(config, min_peak_prominence=1),
    )
    assert low_stats.peak_count == 1 and high_stats.peak_count == 0
    assert low["blobs"] == high["blobs"] != []


def test_log_response_threshold_does_not_change_peak_detections(analyzer, config):
    image = gaussian()
    background = BackgroundStats(0.1, 0)
    low_stats, low = analyzer.analyze_with_diagnostics(image, image, background, config)
    high_stats, high = analyzer.analyze_with_diagnostics(
        image, image, background, replace(config, min_log_response=1),
    )
    assert low_stats.blob_count == 1 and high_stats.blob_count == 0
    assert low["peaks"] == high["peaks"] != []


def test_log_response_threshold_remains_strict(analyzer, config):
    image = gaussian()
    background = BackgroundStats(0.1, 0)
    config = replace(config, blob_min_sigma=3, blob_max_sigma=3, min_log_response=0)
    response = analyzer._detect_blobs(image, background, config)[0][3]
    assert analyzer._detect_blobs(image, background, replace(config, min_log_response=response)) == []
    below = replace(config, min_log_response=float(np.nextafter(response, -np.inf)))
    assert len(analyzer._detect_blobs(image, background, below)) == 1


@pytest.mark.parametrize("distance,count", [(2, 2), (4, 2), (5, 1)])
def test_suppression_keeps_strongest_and_accepts_exact_minimum_distance(analyzer, config, distance, count):
    image = np.zeros((17, 19))
    image[8, 5], image[8, 9] = 2, 1
    peaks = analyzer._detect_peaks(image, BackgroundStats(0, 0), replace(config, min_peak_distance=distance))
    assert len(peaks) == count and peaks[0] == (8, 5, 2.0)


def test_flat_maximum_returns_one_actual_plateau_pixel(analyzer, config):
    image = np.zeros((15, 17))
    image[6:8, 9:11] = 1
    peaks = analyzer._detect_peaks(image, BackgroundStats(0, 0), config)
    assert peaks == [(6, 9, 1.0)]


def test_plateau_label_regression_irregular_components_and_background_in_bounding_box(analyzer):
    mask = np.zeros((12, 14), dtype=bool)
    mask[1, 1] = True
    mask[4, 8] = mask[5, 7] = mask[6, 6] = True  # Bounding-box corner is NOT this label.
    mask[9:11, 10:12] = True
    image = np.full(mask.shape, 99.0)
    image[mask] = 5
    image[5, 7] = 6
    assert analyzer._local_max_coordinates(image, mask) == [(1, 1), (5, 7), (9, 10)]


@pytest.mark.parametrize("sigma", [1.0, 3.0, 6.0])
def test_single_log_scale_and_response_definition(analyzer, config, sigma):
    image = gaussian(sigma=sigma)
    cfg = replace(config, blob_min_sigma=sigma, blob_max_sigma=sigma)
    blobs = analyzer._detect_blobs(image, BackgroundStats(0.1, 0), cfg)
    assert len(blobs) == 1 and blobs[0][:3] == (27, 43, sigma)
    response = -sigma**2 * ndimage.gaussian_laplace(image, sigma, mode="reflect")
    assert blobs[0][3] == pytest.approx(response[27, 43])


def test_multiple_scales_do_not_duplicate_an_isolated_spot(analyzer, config):
    image = gaussian()
    blobs = analyzer._detect_blobs(image, BackgroundStats(0.1, 0), config)
    assert len(blobs) == 1 and blobs[0][:3] == (27, 43, 3.0)
    restricted = analyzer._detect_blobs(image, BackgroundStats(0.1, 0), replace(config, blob_min_sigma=1, blob_max_sigma=2))
    assert restricted[0][2] == 2  # A range endpoint is not evidence of a true width of 2.


def test_disabled_detectors_are_not_called(analyzer, config, monkeypatch):
    def unexpected(*args):
        pytest.fail("Disabled operation was called")
    monkeypatch.setattr(analyzer, "_detect_blobs", unexpected)
    monkeypatch.setattr(analyzer, "_fit_gaussian", unexpected)
    image = gaussian()
    stats, diag = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), replace(config, enable_blob_detection=False))
    assert stats.blob_count == 0 and stats.largest_blob_sigma == 0
    assert stats.spot_width is stats.gaussian_fit_error is None
    assert not diag["blob_detection_enabled"] and not diag["gaussian_fit_enabled"]


def test_gaussian_fit_recovers_known_width_and_small_error(analyzer, config):
    image = gaussian()
    stats, diag = analyzer.analyze_with_diagnostics(image, ndimage.gaussian_filter(image, 1), BackgroundStats(0.1, 0), replace(config, enable_gaussian_fit=True))
    assert stats.spot_width == pytest.approx(3, abs=0.02)
    assert stats.gaussian_fit_error < 1e-5
    assert diag["gaussian_fit_success"] is True


@pytest.mark.parametrize("image", [np.ones((9, 9)), np.eye(3)])
def test_unsuitable_fit_patch_returns_none(analyzer, config, image):
    assert analyzer._fit_gaussian(image, (1, 1, 1.0), config) is None


@pytest.mark.parametrize("failure", [ValueError, RuntimeError, FloatingPointError, None])
def test_fit_solver_failure_is_graceful(analyzer, config, monkeypatch, failure):
    def fail(*args, **kwargs):
        if failure is not None:
            raise failure("synthetic solver failure")
        return SimpleNamespace(success=False)
    monkeypatch.setattr(module, "least_squares", fail)
    image = gaussian()
    stats, diag = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), replace(config, enable_gaussian_fit=True))
    assert stats.peak_count == 1
    assert stats.spot_width is stats.gaussian_fit_error is None
    assert not diag["gaussian_fit_success"]


def test_original_used_for_blobs_and_fit_smoothed_for_peaks(analyzer, config, monkeypatch):
    original, smooth = gaussian(), np.zeros((65, 79))
    seen = []
    def peaks(image, *args):
        np.testing.assert_array_equal(image, smooth)
        seen.append("peaks")
        return [(27, 43, 0.2)]
    def blobs(image, *args):
        np.testing.assert_array_equal(image, original)
        seen.append("blobs")
        return [(27, 43, 3.0, 0.4)]
    def fit(image, *args):
        np.testing.assert_array_equal(image, original)
        seen.append("fit")
        return (3.0, 0.01)
    for name, substitute in (("_detect_peaks", peaks), ("_detect_blobs", blobs), ("_fit_gaussian", fit)):
        monkeypatch.setattr(analyzer, name, substitute)
    analyzer.analyze(original, smooth, BackgroundStats(0.1, 0), replace(config, enable_gaussian_fit=True))
    assert seen == ["peaks", "blobs", "fit"]


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64", ">u2", ">f4", ">f8"])
def test_dtypes_preservation_readonly_views_and_determinism(analyzer, config, dtype):
    image = np.zeros((17, 23), dtype=dtype)
    image[7, 11] = 200
    image = image[:, ::-1]
    before = image.copy()
    image.setflags(write=False)
    first = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0, 0), config)
    second = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0, 0), config)
    assert first == second and first[0].peak_count == 1
    np.testing.assert_array_equal(image, before)
    assert image.dtype == before.dtype
    first[1]["peaks"].clear()
    assert second[1]["peaks"]  # Diagnostics are independent across calls.


@pytest.mark.parametrize("invalid,error", [
    (None, TypeError), ([[1]], TypeError), (np.array(1), ValueError), (np.ones(3), ValueError),
    (np.ones((2, 2, 3)), ValueError), (np.empty((0, 3)), ValueError), (np.empty((3, 0)), ValueError),
    (np.ones((2, 2), dtype=bool), TypeError), (np.ones((2, 2), dtype=complex), TypeError),
    (np.array([["bad"]]), TypeError), (np.array([[1]], dtype=object), TypeError),
    (np.array([[np.nan]]), ValueError), (np.array([[np.inf]]), ValueError), (np.array([[-np.inf]]), ValueError),
])
def test_invalid_arrays_in_either_position(analyzer, config, invalid, error):
    good = np.ones((2, 2))
    for original, smooth in ((invalid, good), (good, invalid)):
        with pytest.raises(error):
            analyzer.analyze(original, smooth, BackgroundStats(0, 1), config)


def test_mismatched_shapes(analyzer, config):
    with pytest.raises(ValueError, match="same shape"):
        analyzer.analyze(np.ones((2, 3)), np.ones((3, 2)), BackgroundStats(0, 1), config)


@pytest.mark.parametrize("background,config", [(None, FeatureExtractionConfig()), ({}, FeatureExtractionConfig()), (BackgroundStats(0, 1), None), (BackgroundStats(0, 1), {})])
def test_invalid_background_or_config_types(analyzer, background, config):
    with pytest.raises(TypeError):
        analyzer.analyze(np.ones((3, 3)), np.ones((3, 3)), background, config)


@pytest.mark.parametrize("field,value,error", [
    ("noise", -1, ValueError), ("noise", True, TypeError), ("noise", np.nan, ValueError),
    ("level", np.inf, ValueError), ("level", "bad", TypeError),
])
def test_mutated_background_is_revalidated(analyzer, config, field, value, error):
    background = BackgroundStats(0, 1)
    setattr(background, field, value)
    with pytest.raises(error):
        analyzer.analyze(np.ones((3, 3)), np.ones((3, 3)), background, config)


@pytest.mark.parametrize("field,value,error", [
    ("min_peak_distance", 0, ValueError), ("min_peak_distance", True, TypeError),
    ("min_peak_prominence", -1, ValueError), ("min_peak_prominence", np.nan, TypeError),
    ("peak_baseline_window", 0, ValueError), ("peak_baseline_window", 4, ValueError),
    ("peak_baseline_window", True, TypeError), ("peak_baseline_window", 9.0, TypeError),
    ("min_log_response", -1, ValueError), ("min_log_response", np.inf, TypeError),
    ("min_log_response", np.nan, TypeError), ("min_log_response", True, TypeError),
    ("blob_min_sigma", 0, ValueError), ("blob_max_sigma", 0.5, ValueError),
    ("enable_blob_detection", 1, TypeError), ("enable_gaussian_fit", "yes", TypeError),
])
def test_mutated_config_is_revalidated(analyzer, config, field, value, error):
    setattr(config, field, value)
    with pytest.raises(error):
        analyzer.analyze(np.ones((3, 3)), np.ones((3, 3)), BackgroundStats(0, 1), config)


def test_nonfinite_threshold_is_rejected(analyzer, config):
    with pytest.raises(ValueError, match="threshold is not finite"):
        analyzer.analyze(np.ones((3, 3)), np.ones((3, 3)), BackgroundStats(1e308, 1e308), config)


def test_border_spot_is_permitted_but_not_assumed_unbiased(analyzer, config):
    image = gaussian(centre=(0, 43), sigma=2)
    _, diag = analyzer.analyze_with_diagnostics(image, image, BackgroundStats(0.1, 0), config)
    assert diag["peaks"][0][:2] == (0, 43)
    assert any(b[0] <= 1 and abs(b[1]-43) <= 1 for b in diag["blobs"])
