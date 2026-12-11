"""Exercise the diagnostic tool with temporary synthetic images only."""

import json

import numpy as np
from PIL import Image
import pytest

from scripts import inspect_background
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "preprocessing.json").write_text("{}", encoding="utf-8")
    (config_dir / "feature_extraction.json").write_text('{"threshold_k": 2.0}', encoding="utf-8")
    return tmp_path


def test_rgb_png_uses_existing_luminance_conversion_roi_and_8bit_scale(workspace):
    pixels = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    source = workspace / "synthetic.png"
    Image.fromarray(pixels).save(source)
    before = source.read_bytes()

    result, units = inspect_background.load_pixels(source, roi=(2, 1, 3, 2))

    cropped = pixels[1:3, 2:5].astype(np.float32)
    expected = (0.299 * cropped[..., 0] + 0.587 * cropped[..., 1] + 0.114 * cropped[..., 2]) / 255
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert "scale=255" in units
    assert source.read_bytes() == before


def test_jpeg_is_accepted_and_scaled(workspace):
    source = workspace / "synthetic.jpg"
    Image.fromarray(np.full((4, 6), 128, dtype=np.uint8)).save(source)

    pixels, _ = inspect_background.load_pixels(source)

    np.testing.assert_allclose(pixels, 128 / 255, rtol=1e-6)


def test_16bit_tiff_preserves_values_without_explicit_scaling(workspace):
    source = workspace / "synthetic.tiff"
    original = np.array([[0, 1024, 65535]], dtype=np.uint16)
    Image.fromarray(original).save(source)

    pixels, units = inspect_background.load_pixels(source)

    np.testing.assert_array_equal(pixels, original.astype(np.float32))
    assert "no normalisation" in units


def test_explicit_image_config_controls_scaling_and_roi(workspace):
    source = workspace / "synthetic.tiff"
    Image.fromarray(np.array([[10, 110, 210, 310]], dtype=np.uint16)).save(source)
    config_path = workspace / "custom.json"
    config_path.write_text(json.dumps({
        "black_level": 10, "signal_scale": 200, "roi": [1, 0, 2, 1],
    }), encoding="utf-8")

    pixels, _ = inspect_background.load_pixels(source, preprocessing_config=config_path)
    overridden, _ = inspect_background.load_pixels(source, roi=(0, 0, 1, 1), preprocessing_config=config_path)

    np.testing.assert_array_equal(pixels, [[0.5, 1.0]])
    np.testing.assert_array_equal(overridden, [[0.0]])


def test_preprocessed_npy_keeps_dtype_values_and_ignores_image_config_roi(workspace):
    source = workspace / "prepared.npy"
    original = np.array([[-2.5, 0.25, 0.75], [1, 12, 4096]], dtype=">f8")
    np.save(source, original)
    before = source.read_bytes()
    (workspace / "config/preprocessing.json").write_text('{"roi": [999, 999, 1, 1]}', encoding="utf-8")

    pixels, units = inspect_background.load_pixels(source)
    cropped, _ = inspect_background.load_pixels(source, roi=(1, 0, 2, 2))

    np.testing.assert_array_equal(pixels, original)
    np.testing.assert_array_equal(cropped, original[:, 1:])
    assert pixels.dtype == original.dtype
    assert "no normalisation" in units
    assert source.read_bytes() == before


def test_diagnostic_threshold_deviation_and_strict_mask_use_actual_stats():
    pixels = np.array([[0, 0, 1], [2, 3, 10]], dtype=np.float32)
    before = pixels.copy()
    config = FeatureExtractionConfig(threshold_k=2)

    stats, threshold, deviation, mask, percentage = inspect_background.diagnostic_measurements(pixels, config)

    assert stats.level == 1.5
    assert stats.noise == pytest.approx(1.4826 * 1.5)
    assert threshold == pytest.approx(1.5 + 2 * 1.4826 * 1.5)
    np.testing.assert_array_equal(deviation, [[1.5, 1.5, 0.5], [0.5, 1.5, 8.5]])
    np.testing.assert_array_equal(mask, [[False, False, False], [False, False, True]])
    assert percentage == pytest.approx(100 / 6)
    np.testing.assert_array_equal(pixels, before)


def test_zero_mad_uses_strictly_above_median_not_greater_or_equal():
    stats, threshold, _, mask, percentage = inspect_background.diagnostic_measurements(
        np.array([[0, 0, 0, 1]]), FeatureExtractionConfig(),
    )

    assert stats.noise == threshold == 0
    np.testing.assert_array_equal(mask, [[False, False, False, True]])
    assert percentage == 25


@pytest.mark.parametrize("override, expected", [(None, 2.0), ("3.5", 3.5)])
def test_main_uses_configured_threshold_or_cli_override(workspace, monkeypatch, capsys, override, expected):
    source = workspace / "prepared.npy"
    np.save(source, np.arange(6, dtype=np.float32).reshape(2, 3))
    captured = {}

    def capture_plot(pixels, stats, threshold, deviation, mask, source, units, threshold_k, show):
        captured.update(threshold_k=threshold_k, threshold=threshold, stats=stats)
        return workspace / "comparison.png"

    monkeypatch.setattr(inspect_background, "save_comparison", capture_plot)
    arguments = [str(source)] + ([] if override is None else ["--threshold-k", override])

    assert inspect_background.main(arguments) == 0
    assert captured["threshold_k"] == expected
    assert captured["threshold"] == captured["stats"].level + expected * captured["stats"].noise
    output = capsys.readouterr().out
    assert "Background level:" in output
    assert "Noise estimate" in output
    assert "Pixels above threshold:" in output
    assert "Diagnostic only" in output


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "text"])
def test_cli_rejects_invalid_thresholds(workspace, capsys, value):
    with pytest.raises(SystemExit) as error:
        inspect_background.main(["unused.npy", "--threshold-k", value])

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "pixels",
    [np.zeros((2, 3, 3)), np.empty((0, 3)), np.ones((2, 2), dtype=bool),
     np.array([[1 + 2j]]), np.array([["text"]]), np.array([[1]], dtype=object),
     np.array([[np.nan]]), np.array([[np.inf]])],
    ids=["rgb", "empty", "bool", "complex", "string", "object", "nan", "infinity"],
)
def test_cli_rejects_invalid_npy_arrays(workspace, capsys, pixels):
    source = workspace / "invalid.npy"
    np.save(source, pixels)

    with pytest.raises(SystemExit) as error:
        inspect_background.main([str(source)])

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not (workspace / "data/processed/diagnostics").exists()


@pytest.mark.parametrize("kind", ["missing", "corrupt_png", "corrupt_npy", "empty_npy", "unsupported"])
def test_cli_reports_file_errors(workspace, capsys, kind):
    filenames = {"missing": "missing.png", "corrupt_png": "bad.png", "corrupt_npy": "bad.npy",
                 "empty_npy": "empty.npy", "unsupported": "image.txt"}
    source = workspace / filenames[kind]
    if kind != "missing":
        source.write_bytes(b"" if kind == "empty_npy" else b"not an image")

    with pytest.raises(SystemExit) as error:
        inspect_background.main([str(source)])

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_rejects_out_of_bounds_roi(workspace, capsys):
    source = workspace / "prepared.npy"
    np.save(source, np.ones((2, 3)))

    with pytest.raises(SystemExit) as error:
        inspect_background.main([str(source), "--roi", "2", "0", "2", "1"])

    assert error.value.code == 2
    assert "ROI extends beyond image width" in capsys.readouterr().err


def test_rejects_preprocessing_config_for_already_prepared_array(workspace):
    source = workspace / "prepared.npy"
    np.save(source, np.ones((2, 3)))

    with pytest.raises(ValueError, match="not preprocessed .npy"):
        inspect_background.load_pixels(source, preprocessing_config="config/preprocessing.json")


@pytest.mark.parametrize("suffix", [".png", ".npy"])
def test_rendered_comparison_is_saved_without_overwriting_input_or_previous_plot(workspace, capsys, suffix):
    pytest.importorskip("matplotlib")
    source = workspace / f"synthetic{suffix}"
    pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
    if suffix == ".png":
        Image.fromarray(pixels).save(source)
    else:
        np.save(source, pixels.astype(np.float32) / 255)
    before = source.read_bytes()

    assert inspect_background.main([str(source)]) == 0
    directory = workspace / "data/processed/diagnostics"
    first, = directory.glob("*.png")
    saved = first.read_bytes()
    assert inspect_background.main([str(source)]) == 0

    assert len(list(directory.glob("*.png"))) == 2
    assert source.read_bytes() == before
    assert first.read_bytes() == saved
    with Image.open(first) as figure:
        assert figure.format == "PNG"
        assert figure.width > 1000 and figure.height > 1000
    assert "Saved comparison:" in capsys.readouterr().out
