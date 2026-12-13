"""Feature configuration tests use only ordinary values and temporary JSON files."""

from dataclasses import asdict
import json

import pytest

from src.classification_system.feature_extraction.feature_extraction_config import (
    FeatureExtractionConfig,
)


DEFAULT_VALUES = {
    "background_method": "median_mad",
    "gaussian_sigma": 1.0,
    "threshold_k": 4.0,
    "min_region_area": 3,
    "min_peak_distance": 4,
    "min_peak_prominence": 0.05,
    "blob_min_sigma": 1.0,
    "blob_max_sigma": 8.0,
    "enable_blob_detection": True,
    "enable_gaussian_fit": False,
    "feature_version": "v1",
    "peak_baseline_window": 9,
    "min_log_response": 0.05,
}

CUSTOM_VALUES = {
    "background_method": "median_mad",
    "gaussian_sigma": 0.75,
    "threshold_k": 2.5,
    "min_region_area": 7,
    "min_peak_distance": 2,
    "min_peak_prominence": 0.125,
    "blob_min_sigma": 0.5,
    "blob_max_sigma": 4.5,
    "enable_blob_detection": False,
    "enable_gaussian_fit": True,
    "feature_version": "features-v2",
    "peak_baseline_window": 13,
    "min_log_response": 0.025,
}

FLOAT_FIELDS = [
    "gaussian_sigma", "threshold_k", "min_peak_prominence",
    "blob_min_sigma", "blob_max_sigma", "min_log_response",
]
INTEGER_FIELDS = ["min_region_area", "min_peak_distance", "peak_baseline_window"]
BOOLEAN_FIELDS = ["enable_blob_detection", "enable_gaussian_fit"]


def test_all_defaults_are_valid():
    config = FeatureExtractionConfig()

    config.validate()

    assert asdict(config) == DEFAULT_VALUES
    assert config.enable_blob_detection is True
    assert config.enable_gaussian_fit is False


def test_valid_custom_settings_are_preserved():
    config = FeatureExtractionConfig(**CUSTOM_VALUES)

    config.validate()

    assert asdict(config) == CUSTOM_VALUES


def test_smallest_integer_counts_and_small_positive_parameters_are_valid():
    config = FeatureExtractionConfig(
        gaussian_sigma=0,
        threshold_k=1e-12,
        min_region_area=1,
        min_peak_distance=1,
        min_peak_prominence=0,
        peak_baseline_window=1,
        min_log_response=0,
        blob_min_sigma=1e-12,
        blob_max_sigma=1e-12,
    )

    config.validate()


@pytest.mark.parametrize("name", FLOAT_FIELDS)
@pytest.mark.parametrize("value", [1, 1.5])
def test_float_parameters_accept_finite_python_ints_and_floats(name, value):
    config = FeatureExtractionConfig(**{name: value})

    config.validate()

    assert getattr(config, name) == value


@pytest.mark.parametrize("name", ["gaussian_sigma", "min_peak_prominence", "min_log_response"])
def test_zero_is_valid_for_smoothing_and_contrast_thresholds(name):
    FeatureExtractionConfig(**{name: 0.0}).validate()


@pytest.mark.parametrize("name", ["threshold_k", "blob_min_sigma", "blob_max_sigma"])
def test_zero_is_invalid_for_strictly_positive_float_parameters(name):
    with pytest.raises(ValueError, match=name):
        FeatureExtractionConfig(**{name: 0.0}).validate()


@pytest.mark.parametrize("name", FLOAT_FIELDS)
@pytest.mark.parametrize("value", [-1, -0.01])
def test_rejects_negative_float_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("name", FLOAT_FIELDS)
@pytest.mark.parametrize("value", [None, "1", [], {}, True, False, 1 + 2j])
def test_rejects_invalid_float_parameter_types_including_booleans(name, value):
    with pytest.raises(TypeError, match=f"{name} must be a finite numeric value"):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("name", FLOAT_FIELDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_float_parameters(name, value):
    # This config class categorises non-finite values as TypeError.
    with pytest.raises(TypeError, match=f"{name} must be a finite numeric value"):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("name", INTEGER_FIELDS)
@pytest.mark.parametrize("value", [1, 7])
def test_accepts_positive_integer_parameters(name, value):
    FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("window", [2, 8, 10])
def test_peak_baseline_window_rejects_positive_even_integers(window):
    with pytest.raises(ValueError, match="peak_baseline_window must be odd"):
        FeatureExtractionConfig(peak_baseline_window=window).validate()


def test_existing_positional_configuration_arguments_keep_their_meaning():
    legacy = {name: value for name, value in CUSTOM_VALUES.items()
              if name not in ("peak_baseline_window", "min_log_response")}
    config = FeatureExtractionConfig(*legacy.values())
    config.validate()
    assert asdict(config) == {**legacy, "peak_baseline_window": 9, "min_log_response": 0.05}


@pytest.mark.parametrize("name", INTEGER_FIELDS)
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_non_positive_integer_parameters(name, value):
    with pytest.raises(ValueError, match=f"{name} must be greater than zero"):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("name", INTEGER_FIELDS)
@pytest.mark.parametrize(
    "value", [1.0, 1.5, "1", None, True, False, [], float("nan"), float("inf"), float("-inf")]
)
def test_rejects_invalid_integer_parameter_types(name, value):
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize("minimum, maximum", [(1, 1), (0.25, 2.5), (8, 8)])
def test_blob_sigma_bounds_allow_equality_and_increasing_ranges(minimum, maximum):
    FeatureExtractionConfig(blob_min_sigma=minimum, blob_max_sigma=maximum).validate()


@pytest.mark.parametrize("enabled", [False, True])
def test_rejects_reversed_blob_sigmas_even_when_detection_is_disabled(enabled):
    config = FeatureExtractionConfig(
        blob_min_sigma=2, blob_max_sigma=1, enable_blob_detection=enabled
    )

    with pytest.raises(ValueError, match="blob_max_sigma must be >= blob_min_sigma"):
        config.validate()


def test_disabled_blob_detection_still_requires_valid_sigmas():
    with pytest.raises(ValueError, match="blob_min_sigma"):
        FeatureExtractionConfig(enable_blob_detection=False, blob_min_sigma=0).validate()


@pytest.mark.parametrize("blobs", [False, True])
@pytest.mark.parametrize("gaussian_fit", [False, True])
def test_blob_detection_and_gaussian_fitting_can_be_toggled_independently(blobs, gaussian_fit):
    config = FeatureExtractionConfig(
        enable_blob_detection=blobs, enable_gaussian_fit=gaussian_fit
    )

    config.validate()

    assert config.enable_blob_detection is blobs
    assert config.enable_gaussian_fit is gaussian_fit


@pytest.mark.parametrize("name", BOOLEAN_FIELDS)
@pytest.mark.parametrize("value", [0, 1, None, "true", []])
def test_feature_toggles_require_actual_booleans(name, value):
    with pytest.raises(TypeError, match=f"{name} must be a boolean"):
        FeatureExtractionConfig(**{name: value}).validate()


@pytest.mark.parametrize(
    "method", ["", "mean_std", "MEDIAN_MAD", " median_mad ", None, 1, True, [], {}]
)
def test_rejects_unsupported_or_invalid_background_methods(method):
    with pytest.raises(ValueError, match="Unsupported background_method"):
        FeatureExtractionConfig(background_method=method).validate()


@pytest.mark.parametrize("version", ["v1", "features-v2", "2026.12-test"])
def test_accepts_non_empty_feature_versions(version):
    config = FeatureExtractionConfig(feature_version=version)

    config.validate()

    assert config.feature_version == version


@pytest.mark.parametrize("version", ["", " ", "\t\n", None, 1, True, [], b"v1"])
def test_rejects_invalid_or_blank_feature_versions(version):
    with pytest.raises(ValueError, match="feature_version must be a non-empty string"):
        FeatureExtractionConfig(feature_version=version).validate()


def test_validation_is_explicit_for_direct_construction():
    config = FeatureExtractionConfig(threshold_k=0)

    with pytest.raises(ValueError, match="threshold_k"):
        config.validate()


def test_configuration_instances_are_independent():
    first = FeatureExtractionConfig()
    second = FeatureExtractionConfig()

    first.threshold_k = 9
    first.enable_blob_detection = False
    first.feature_version = "changed"
    first.peak_baseline_window = 15
    first.min_log_response = 0.2
    first.validate()

    assert asdict(second) == DEFAULT_VALUES
    assert asdict(FeatureExtractionConfig()) == DEFAULT_VALUES
    assert first.threshold_k == 9
    assert first.enable_blob_detection is False
    assert first.feature_version == "changed"


@pytest.mark.parametrize("as_string", [False, True], ids=["path", "string"])
def test_from_json_loads_complete_settings(tmp_path, as_string):
    path = tmp_path / "features.json"
    path.write_text(json.dumps(CUSTOM_VALUES), encoding="utf-8")

    config = FeatureExtractionConfig.from_json(str(path) if as_string else path)

    assert isinstance(config, FeatureExtractionConfig)
    assert asdict(config) == CUSTOM_VALUES
    assert config.enable_blob_detection is False
    assert config.enable_gaussian_fit is True


@pytest.mark.parametrize(
    "settings",
    [{}, {"threshold_k": 2.0}, {"enable_blob_detection": False, "enable_gaussian_fit": True},
     {"feature_version": "json-v2"}, {"min_peak_distance": 2, "min_peak_prominence": 0.2}],
)
def test_from_json_uses_defaults_for_omitted_fields(tmp_path, settings):
    path = tmp_path / "features.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    config = FeatureExtractionConfig.from_json(path)

    assert asdict(config) == {**DEFAULT_VALUES, **settings}


@pytest.mark.parametrize(
    "settings, error, message",
    [
        ({"background_method": "mean"}, ValueError, "background_method"),
        ({"gaussian_sigma": -1}, ValueError, "gaussian_sigma"),
        ({"threshold_k": 0}, ValueError, "threshold_k"),
        ({"min_region_area": 1.5}, TypeError, "min_region_area"),
        ({"min_peak_distance": 0}, ValueError, "min_peak_distance"),
        ({"min_peak_prominence": -0.1}, ValueError, "min_peak_prominence"),
        ({"peak_baseline_window": 4}, ValueError, "peak_baseline_window"),
        ({"peak_baseline_window": True}, TypeError, "peak_baseline_window"),
        ({"min_log_response": -0.1}, ValueError, "min_log_response"),
        ({"min_log_response": False}, TypeError, "min_log_response"),
        ({"blob_min_sigma": 4, "blob_max_sigma": 2}, ValueError, "blob_max_sigma"),
        ({"enable_blob_detection": "false"}, TypeError, "enable_blob_detection"),
        ({"enable_gaussian_fit": 1}, TypeError, "enable_gaussian_fit"),
        ({"feature_version": " "}, ValueError, "feature_version"),
    ],
)
def test_from_json_validates_settings(tmp_path, settings, error, message):
    path = tmp_path / "features.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(error, match=message):
        FeatureExtractionConfig.from_json(path)


def test_from_json_rejects_numeric_overflow_to_infinity(tmp_path):
    path = tmp_path / "features.json"
    path.write_text('{"threshold_k": 1e309}', encoding="utf-8")

    with pytest.raises(TypeError, match="threshold_k must be a finite numeric value"):
        FeatureExtractionConfig.from_json(path)


def test_from_json_rejects_unknown_fields(tmp_path):
    path = tmp_path / "features.json"
    path.write_text('{"threshold_k": 2, "unknown_setting": 1}', encoding="utf-8")

    with pytest.raises(TypeError, match="unknown_setting"):
        FeatureExtractionConfig.from_json(path)


@pytest.mark.parametrize("contents", ["", '{"threshold_k":', '{"threshold_k": 2,}'])
def test_from_json_rejects_malformed_json(tmp_path, contents):
    path = tmp_path / "features.json"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        FeatureExtractionConfig.from_json(path)


@pytest.mark.parametrize("contents", ["[]", "null", "42", '"settings"', "true"])
def test_from_json_requires_an_object(tmp_path, contents):
    path = tmp_path / "features.json"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="Configuration JSON must contain an object"):
        FeatureExtractionConfig.from_json(path)


def test_from_json_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        FeatureExtractionConfig.from_json(tmp_path / "missing.json")
