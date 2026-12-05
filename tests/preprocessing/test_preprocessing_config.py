"""Configuration is validated explicitly or when loaded from JSON."""

import json

import pytest

from src.preprocessing.preprocessing_config import PreprocessingConfig


def test_defaults_are_valid():
    config = PreprocessingConfig()

    config.validate()

    assert config.roi is None
    assert config.output_size == (160, 160)
    assert config.intensity_mode == "fixed"
    assert config.black_level == 0.0
    assert config.signal_scale == 255.0
    assert config.preprocessing_version == "v1"


@pytest.mark.parametrize("mode", ["fixed", "none"])
def test_custom_values_and_smallest_dimensions_are_valid(mode):
    config = PreprocessingConfig(
        roi=(0, 0, 1, 1),
        output_size=(1, 7),
        intensity_mode=mode,
        black_level=-12.5,
        signal_scale=0.5,
        preprocessing_version="synthetic-v2",
    )

    config.validate()

    assert config.roi == (0, 0, 1, 1)
    assert config.output_size == (1, 7)
    assert config.black_level == -12.5
    assert config.signal_scale == 0.5
    assert config.preprocessing_version == "synthetic-v2"


@pytest.mark.parametrize("roi", [(), (0, 0, 1), (0, 0, 1, 1, 1)])
def test_rejects_wrong_roi_length(roi):
    with pytest.raises(ValueError, match="four values"):
        PreprocessingConfig(roi=roi).validate()


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("value", [1.5, "1", True, None])
def test_rejects_non_integer_roi_values(position, value):
    roi = [0, 0, 2, 3]
    roi[position] = value

    with pytest.raises(ValueError, match="ROI values must be integers"):
        PreprocessingConfig(roi=tuple(roi)).validate()


@pytest.mark.parametrize(
    "roi",
    [
        (-1, 0, 2, 3), (0, -1, 2, 3),
        (0, 0, 0, 3), (0, 0, 2, 0),
        (0, 0, -1, 3), (0, 0, 2, -1),
    ],
)
def test_rejects_invalid_roi_coordinates_and_sizes(roi):
    with pytest.raises(ValueError, match="ROI coordinates or size"):
        PreprocessingConfig(roi=roi).validate()


@pytest.mark.parametrize("size", [(), (1,), (1, 2, 3)])
def test_rejects_wrong_output_size_length(size):
    with pytest.raises(ValueError, match="two values"):
        PreprocessingConfig(output_size=size).validate()


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("value", [0, -1, 1.5, "1", True, None])
def test_rejects_invalid_output_dimensions(position, value):
    size = [2, 3]
    size[position] = value

    with pytest.raises(ValueError, match="positive integers"):
        PreprocessingConfig(output_size=tuple(size)).validate()


@pytest.mark.parametrize("mode", ["", "FIXED", "normalize", None, 1])
def test_rejects_unsupported_intensity_mode(mode):
    with pytest.raises(ValueError, match="intensity_mode"):
        PreprocessingConfig(intensity_mode=mode).validate()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_black_level(value):
    with pytest.raises(ValueError, match="black_level must be finite"):
        PreprocessingConfig(black_level=value).validate()


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("mode", ["fixed", "none"])
def test_rejects_invalid_signal_scale_even_without_scaling(value, mode):
    with pytest.raises(ValueError, match="signal_scale must be positive and finite"):
        PreprocessingConfig(signal_scale=value, intensity_mode=mode).validate()


def test_validation_is_explicit_after_direct_construction():
    config = PreprocessingConfig(signal_scale=0)

    with pytest.raises(ValueError, match="signal_scale"):
        config.validate()


def test_loads_complete_json_config_and_converts_lists_to_tuples(tmp_path):
    path = tmp_path / "settings.json"
    settings = {
        "roi": [4, 5, 20, 30],
        "output_size": [80, 60],
        "intensity_mode": "none",
        "black_level": -2.5,
        "signal_scale": 4095.0,
        "preprocessing_version": "synthetic-v2",
    }
    path.write_text(json.dumps(settings), encoding="utf-8")

    config = PreprocessingConfig.from_json(str(path))

    expected = {**settings, "roi": (4, 5, 20, 30), "output_size": (80, 60)}
    assert config == PreprocessingConfig(**expected)
    assert isinstance(config.roi, tuple)
    assert isinstance(config.output_size, tuple)


@pytest.mark.parametrize("settings", [{}, {"roi": None}, {"black_level": 10.0}])
def test_json_omitted_fields_use_defaults(tmp_path, settings):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    assert PreprocessingConfig.from_json(path) == PreprocessingConfig(**settings)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"roi": [0, 0, 0, 1]}, "ROI"),
        ({"output_size": [0, 5]}, "Output dimensions"),
        ({"intensity_mode": "invalid"}, "intensity_mode"),
        ({"signal_scale": 0}, "signal_scale"),
    ],
)
def test_json_loading_runs_validation(tmp_path, settings, message):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        PreprocessingConfig.from_json(path)


def test_json_loading_rejects_unknown_settings(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"unknown_setting": 1}', encoding="utf-8")

    with pytest.raises(TypeError, match="unknown_setting"):
        PreprocessingConfig.from_json(path)


def test_json_loading_rejects_malformed_json(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"roi":', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        PreprocessingConfig.from_json(path)


def test_json_loading_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        PreprocessingConfig.from_json(tmp_path / "missing.json")
