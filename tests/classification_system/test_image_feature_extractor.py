"""Synthetic integration checks for the evidence coordinator (no class labels)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src.preprocessing.prepared_image import PreparedImage
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.classification_system.feature_extraction.image_features import (
    BackgroundStats, RegionStats, SpotStats, ImageFeatures,
)


NAMES = (
    "background_level", "background_noise", "signal_to_noise", "region_count",
    "largest_region_area", "total_bright_area", "total_signal", "peak_count",
    "max_peak_prominence", "blob_count", "largest_blob_sigma", "spot_width",
    "gaussian_fit_error",
)


def prepared(pixels=None, **kwargs):
    if pixels is None:
        y, x = np.indices((49, 61))
        pixels = 0.1 + 0.8*np.exp(-((y-21)**2 + (x-35)**2)/18)
    return PreparedImage(np.asarray(pixels, dtype=np.float32), "synthetic", None, "prep-test", **kwargs)


@pytest.mark.parametrize("blobs,fit", [(False, False), (True, False), (False, True), (True, True)])
def test_end_to_end_structure_vector_metadata_and_diagnostics(blobs, fit):
    frame = prepared()
    config = FeatureExtractionConfig(enable_blob_detection=blobs, enable_gaussian_fit=fit,
                                     blob_max_sigma=6, feature_version="integration-v1")
    features, diagnostics = ImageFeatureExtractor(config).extract_with_diagnostics(frame)
    assert isinstance(features, ImageFeatures)
    assert isinstance(features.background, BackgroundStats)
    assert isinstance(features.regions, RegionStats)
    assert isinstance(features.spots, SpotStats)
    assert features.source_id == frame.source_id
    assert features.feature_version == "integration-v1"
    vector = features.to_vector()
    assert vector.shape == (13,) and vector.dtype == np.float32
    assert ImageFeatures.FEATURE_NAMES == NAMES
    data = features.to_dict()
    expected = [np.nan if data[n] is None else data[n] for n in NAMES]
    np.testing.assert_array_equal(vector, np.array(expected, dtype=np.float32))
    assert np.isfinite(vector[:11]).all()
    assert np.isfinite(vector[11:]).all() if fit else np.isnan(vector[11:]).all()
    assert features.spots.peak_count == 1
    assert features.spots.blob_count == int(blobs)
    if fit:
        assert features.spots.spot_width == pytest.approx(3, abs=0.05)
    assert diagnostics["spots"]["peaks"][0][:2] == (21, 35)
    if blobs:
        assert diagnostics["spots"]["blobs"][0][:2] == (21, 35)
    regions = diagnostics["regions"]
    for name in ("candidate_mask", "accepted_mask", "labels"):
        assert regions[name].shape == frame.shape
    assert regions["candidate_mask"].dtype == regions["accepted_mask"].dtype == bool
    assert regions["labels"].dtype == np.int32
    np.testing.assert_array_equal(regions["accepted_mask"], regions["labels"] > 0)
    np.testing.assert_array_equal(regions["candidate_mask"], diagnostics["smoothed_image"] > regions["threshold"])
    assert np.count_nonzero(regions["accepted_mask"]) == features.regions.total_bright_area


@pytest.mark.parametrize("sigma", [0, 1.5])
def test_unsmoothed_background_independent_arrays_and_determinism(sigma):
    frame = prepared()
    before = frame.pixels.copy()
    frame.pixels.flags.writeable = False
    config = FeatureExtractionConfig(gaussian_sigma=sigma)
    extractor = ImageFeatureExtractor(config)
    features, diagnostics = extractor.extract_with_diagnostics(frame)
    assert features.background == BackgroundEstimator().estimate(before, config)
    original, smoothed = diagnostics["original_image"], diagnostics["smoothed_image"]
    assert original.dtype == smoothed.dtype == np.float64
    np.testing.assert_array_equal(original, before)
    expected = gaussian_filter(before.astype(np.float64), sigma, mode="reflect", truncate=4) if sigma else before
    np.testing.assert_array_equal(smoothed, expected)
    assert not np.shares_memory(original, frame.pixels)
    assert not np.shares_memory(original, smoothed)
    np.testing.assert_array_equal(extractor.extract(frame).to_vector(), features.to_vector())
    original[:] = -1
    smoothed[:] = -2
    np.testing.assert_array_equal(frame.pixels, before)


def test_injection_order_inputs_and_per_call_configuration_snapshot():
    frame = prepared()
    config = FeatureExtractionConfig(gaussian_sigma=1, feature_version="before")
    calls, snapshots = [], []
    background = BackgroundStats(0.1, 0.02)
    regions = RegionStats(0, 0, 0, 0)
    spots = SpotStats(0, 0, 0, 0)
    originals, workings = [], []

    def estimate(image, cfg):
        calls.append("background")
        snapshots.append(cfg)
        originals.append(image)
        np.testing.assert_array_equal(image, frame.pixels)
        config.gaussian_sigma = 0
        config.feature_version = "after"
        return background

    def region(image, bg, cfg):
        calls.append("regions")
        assert cfg is snapshots[-1] and bg is background
        workings.append(image)
        expected = gaussian_filter(originals[-1], cfg.gaussian_sigma) if cfg.gaussian_sigma else originals[-1]
        np.testing.assert_array_equal(image, expected)
        return regions, {"threshold": 1.0}

    def spot(original, working, bg, cfg):
        calls.append("spots")
        assert original is originals[-1] and working is workings[-1]
        assert bg is background and cfg is snapshots[-1]
        return spots, {"peaks": [], "blobs": []}

    extractor = ImageFeatureExtractor(config, SimpleNamespace(estimate=estimate),
                                     SimpleNamespace(analyze_with_diagnostics=region),
                                     SimpleNamespace(analyze_with_diagnostics=spot))
    first, diagnostics = extractor.extract_with_diagnostics(frame)
    second = extractor.extract(frame)
    assert calls == ["background", "regions", "spots"]*2
    assert first.feature_version == "before" and second.feature_version == "after"
    assert snapshots[0] is not config and snapshots[0] is not snapshots[1]
    assert diagnostics["config"] is snapshots[0]
    assert first.background is background and first.regions is regions and first.spots is spots
    assert first.signal_to_noise == pytest.approx((float(frame.pixels.max())-0.1)/0.02)


def test_known_median_mad_and_global_snr():
    frame = prepared([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    features, diag = ImageFeatureExtractor(FeatureExtractionConfig()).extract_with_diagnostics(frame)
    assert features.background == BackgroundStats(4, 2*1.4826)
    assert features.signal_to_noise == pytest.approx(4/(2*1.4826))
    assert diag["signal_to_noise_available"] is True


@pytest.mark.parametrize("noise,level,maximum,expected,available", [
    (0, 2, 3, 0, False), (2, 5, 3, 0, True), (2, 1, 7, 3, True),
    (1e-300, 0, 1, 0, False), (1e-320, 0, 1, 0, False),
    (1, 0, float(np.finfo(np.float32).max), float(np.finfo(np.float32).max), True),
])
def test_snr_zero_unavailable_overflow_and_boundary(noise, level, maximum, expected, available):
    value, valid = ImageFeatureExtractor(FeatureExtractionConfig())._calculate_signal_to_noise(
        np.array([[maximum]]), level, noise)
    assert value == expected and valid is available


def test_uniform_flags_do_not_assign_an_experimental_label():
    features, diag = ImageFeatureExtractor(FeatureExtractionConfig()).extract_with_diagnostics(prepared(np.ones((9, 11))))
    assert features.signal_to_noise == 0 and not diag["signal_to_noise_available"]
    assert set(features.quality_flags) == {"zero_background_noise", "snr_unavailable",
        "no_positive_signal_above_background", "region_threshold_exceeds_image_maximum"}
    assert features.regions.region_count == features.spots.peak_count == features.spots.blob_count == 0


def test_unavailable_snr_is_flagged_when_positive_noise_would_overflow():
    background = SimpleNamespace(estimate=lambda image, config: BackgroundStats(0, 1e-300))
    features, diag = ImageFeatureExtractor(FeatureExtractionConfig(), background_estimator=background).extract_with_diagnostics(prepared())
    assert features.signal_to_noise == 0 and not diag["signal_to_noise_available"]
    assert "snr_unavailable" in features.quality_flags
    assert "zero_background_noise" not in features.quality_flags


def test_preprocessing_quality_warnings_are_not_lost():
    """Regression requirement: downstream evidence must retain known input warnings."""
    frame = prepared(quality_flags=["saturated_input"])
    features = ImageFeatureExtractor(FeatureExtractionConfig()).extract(frame)
    assert "saturated_input" in features.quality_flags
    features.quality_flags.append("local_only")
    assert frame.quality_flags == ["saturated_input"]


@pytest.mark.parametrize("value", [None, {}, np.zeros((2, 2)), "image"])
def test_invalid_input_types(value):
    with pytest.raises(TypeError, match="PreparedImage"):
        ImageFeatureExtractor(FeatureExtractionConfig()).extract(value)


@pytest.mark.parametrize("pixels,error", [
    ([[1]], TypeError), (np.zeros((2, 2), dtype=np.float64), TypeError),
    (np.zeros((2, 2), dtype=np.uint16), TypeError), (np.ones((2, 2), dtype=bool), TypeError),
    (np.array([[1j]]), TypeError), (np.array([["x"]]), TypeError),
    (np.zeros((2,), dtype=np.float32), ValueError), (np.zeros((2, 2, 1), dtype=np.float32), ValueError),
    (np.zeros((0, 2), dtype=np.float32), ValueError),
    (np.array([[np.nan]], dtype=np.float32), ValueError),
    (np.array([[np.inf]], dtype=np.float32), ValueError),
    (np.array([[-np.inf]], dtype=np.float32), ValueError),
])
def test_mutated_invalid_pixels_are_revalidated(pixels, error):
    frame = prepared()
    frame.pixels = pixels
    with pytest.raises(error):
        ImageFeatureExtractor(FeatureExtractionConfig()).extract(frame)


@pytest.mark.parametrize("config", [None, {}, "config"])
def test_invalid_configuration_type(config):
    with pytest.raises(TypeError, match="FeatureExtractionConfig"):
        ImageFeatureExtractor(config)


@pytest.mark.parametrize("name,value", [("gaussian_sigma", -1), ("threshold_k", np.inf),
    ("peak_baseline_window", 4), ("min_log_response", -1), ("enable_blob_detection", 1)])
def test_invalid_configuration_at_construction_and_after_mutation(name, value):
    config = FeatureExtractionConfig()
    extractor = ImageFeatureExtractor(config)
    setattr(config, name, value)
    with pytest.raises((ValueError, TypeError)):
        ImageFeatureExtractor(config)
    with pytest.raises((ValueError, TypeError)):
        extractor.extract(prepared())


@pytest.mark.parametrize("component,method", [("background_estimator", "estimate"),
    ("region_analyzer", "analyze_with_diagnostics"), ("spot_analyzer", "analyze_with_diagnostics")])
def test_unexpected_algorithm_errors_propagate(component, method):
    error = RuntimeError("deliberate algorithm failure")
    def fail(*args):
        raise error
    extractor = ImageFeatureExtractor(FeatureExtractionConfig(), **{component: SimpleNamespace(**{method: fail})})
    with pytest.raises(RuntimeError) as caught:
        extractor.extract(prepared())
    assert caught.value is error


def test_extreme_finite_pixels_use_safe_intermediates_and_vector_rejects_overflow():
    maximum = np.finfo(np.float32).max
    image = np.zeros((11, 13), dtype=np.float32)
    image[4:6, 5:7] = maximum
    features, diag = ImageFeatureExtractor(FeatureExtractionConfig(gaussian_sigma=0, enable_blob_detection=False)).extract_with_diagnostics(prepared(image))
    assert np.isfinite(diag["original_image"]).all()
    assert np.isfinite(features.regions.total_signal)
    assert features.regions.total_signal > float(maximum)
    with pytest.raises(ValueError, match="total_signal exceeds the float32 range"):
        features.to_vector()


def test_log_threshold_changes_only_blob_evidence():
    frame = prepared()
    config = FeatureExtractionConfig()
    base = ImageFeatureExtractor(config).extract(frame).to_dict()
    changed = ImageFeatureExtractor(replace(config, min_log_response=10)).extract(frame).to_dict()
    assert base["blob_count"] > 0 and changed["blob_count"] == 0
    for name in NAMES:
        if name not in ("blob_count", "largest_blob_sigma"):
            assert base[name] == changed[name]
