"""Small synthetic checks of shared region inspection and batch reporting."""

import csv
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from scripts import inspect_regions as single
from scripts import inspect_regions_batch as batch
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/feature_extraction.json").write_text("{}", encoding="utf-8")
    # An image-specific preprocessing file must not impose its ROI on this batch.
    (tmp_path / "config/preprocessing.json").write_text(
        '{"roi": [999, 999, 1, 1], "black_level": 100, "signal_scale": 1}', encoding="utf-8",
    )
    return tmp_path


def save_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((24, 30), 10, dtype=np.uint8)
    pixels[9:12, 13:16] = 210
    Image.fromarray(pixels).save(path)
    return path


def read_summary():
    with (batch.OUTPUT_DIRECTORY / "region_summary.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_rgba_luminance_fixed_scale_and_explicit_roi(workspace):
    path = workspace / "colours.png"
    pixels = np.array([[[0, 0, 0, 255], [255, 0, 0, 255]],
                       [[0, 255, 0, 255], [0, 0, 255, 255]]], dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    before = path.read_bytes()
    values, metadata = single.load_region_pixels(path)
    np.testing.assert_allclose(values, [[0, 0.299], [0.587, 0.114]], atol=1e-7)
    assert (metadata["width"], metadata["height"]) == (2, 2)
    cropped, metadata = single.load_region_pixels(path, (1, 0, 1, 2))
    np.testing.assert_allclose(cropped, [[0.299], [0.114]], atol=1e-7)
    assert json.loads(metadata["roi"]) == [1, 0, 1, 2]
    assert path.read_bytes() == before


@pytest.mark.parametrize("suffix,dtype", [(".tiff", ">u2"), (".npy", ">f8")])
def test_high_depth_and_preprocessed_inputs_are_not_scaled_or_clipped(workspace, suffix, dtype):
    path = workspace / ("pixels" + suffix)
    pixels = np.array([[0, 1024], [4096, 65535]], dtype=dtype)
    if suffix == ".npy":
        np.save(path, pixels)
    else:
        Image.fromarray(pixels).save(path)
    actual, _ = single.load_region_pixels(path)
    np.testing.assert_array_equal(actual, pixels)
    assert not np.shares_memory(actual, pixels)


def test_smoothing_uses_separate_copy_and_unsmoothed_background():
    pixels = np.random.default_rng(73).normal(10, 2, (40, 50))
    pixels[18:22, 23:27] += 30
    before = pixels.copy()
    config = FeatureExtractionConfig(gaussian_sigma=1)
    result = single.analyze_pixels(pixels, config)
    assert result["background"] == BackgroundEstimator().estimate(pixels, config)
    assert result["background"].noise > BackgroundEstimator().estimate(result["working"], config).noise
    assert not np.array_equal(result["working"], pixels)
    assert not np.shares_memory(result["working"], pixels)
    np.testing.assert_array_equal(pixels, before)


def test_zero_mad_smoothing_can_merge_separate_candidates_and_records_match_diagnostics():
    pixels = np.zeros((31, 31))
    pixels[15, 13] = pixels[15, 17] = 1
    config = FeatureExtractionConfig(gaussian_sigma=0, min_region_area=1)
    off = single.analyze_pixels(pixels, config)
    on = single.analyze_pixels(pixels, replace(config, gaussian_sigma=1))
    assert off["stats"].region_count == 2 and on["stats"].region_count == 1
    assert off["background"] == on["background"]
    record = single.measurement_record("synthetic.npy", {}, on)
    assert record["initial_region_count"] == record["accepted_region_count"] + record["rejected_region_count"]
    assert record["total_bright_area"] == np.count_nonzero(on["diagnostics"]["accepted_mask"])
    assert record["candidate_pixels_pct"] == pytest.approx(100 * on["diagnostics"]["candidate_mask"].mean())
    assert record["total_signal"] == pytest.approx(2)
    assert "Zero MAD" in record["warnings"]
    assert json.loads(record["config_json"])["gaussian_sigma"] == 1


@pytest.mark.parametrize("use_named_argument", [True, False])
def test_single_cli_saves_six_panels_without_modifying_input(workspace, use_named_argument, monkeypatch):
    path = save_image(workspace / "single.png")
    before = path.read_bytes()
    panel_counts = []
    # Observe the real figure while still writing the PNG through Matplotlib.
    from matplotlib.figure import Figure
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        panel_counts.append(len(figure.axes))
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    args = ["--image", str(path)] if use_named_argument else [str(path)]
    assert single.main(args + ["--roi", "2", "3", "20", "18", "--gaussian-sigma", "0"]) == 0
    assert panel_counts == [6]
    reports = list(single.OUTPUT_DIRECTORY.glob("*.png"))
    assert len(reports) == 1
    with Image.open(reports[0]) as report:
        assert report.format == "PNG" and report.width > 1000
    assert path.read_bytes() == before


@pytest.mark.parametrize("arguments", [
    ["--image", "input.png", "also.png"], ["--image", "input.png", "--threshold-k", "nan"],
    ["--image", "input.png", "--roi", "99", "0", "5", "5"],
])
def test_invalid_single_arguments_give_clear_errors_without_outputs(workspace, arguments, capsys):
    save_image(workspace / "input.png")
    with pytest.raises(SystemExit) as error:
        single.main(arguments)
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not single.OUTPUT_DIRECTORY.exists()


def test_batch_overrides_sorted_selection_reports_and_reproducible_csv(workspace):
    arguments, originals = [], {}
    for key, folder, _ in batch.GROUPS:
        directory = workspace / folder
        for filename in ("z.png", "a.png"):
            path = save_image(directory / filename)
            originals[path] = path.read_bytes()
        arguments += [f"--{key}-dir", str(directory), f"--{key}-count", "1"]
    assert batch.main(arguments) == 0
    rows = read_summary()
    assert len(rows) == 12  # Three k values and one additional smoothing-off trial per image.
    assert all(r["filename"] == "a.png" and not r["error"] for r in rows)
    for _, folder, _ in batch.GROUPS:
        subset = [r for r in rows if r["source_folder"] == str(workspace / folder)]
        assert {(float(r["threshold_k"]), float(r["gaussian_sigma"])) for r in subset} == {(2, 1), (4, 1), (6, 1), (4, 0)}
        assert len({r["background_median"] for r in subset}) == 1
        assert len({r["scaled_mad_noise"] for r in subset}) == 1
    for record in rows:
        assert int(record["initial_region_count"]) == int(record["accepted_region_count"]) + int(record["rejected_region_count"])
        assert int(record["width"]) == 30 and int(record["height"]) == 24
        assert json.loads(record["config_json"])["threshold_k"] == float(record["threshold_k"])
        assert record["signal_definition"] == single.SIGNAL_DEFINITION
    for filename in [f"{key}_region_report.png" for key, _, _ in batch.GROUPS] + ["region_smoothing_comparison.png"]:
        with Image.open(batch.OUTPUT_DIRECTORY / filename) as report:
            assert report.format == "PNG" and report.width > 1000
    assert all(path.read_bytes() == before for path, before in originals.items())


def test_batch_continues_after_corrupt_file_and_handles_shortages(workspace, capsys):
    directory = workspace / "custom"
    save_image(directory / "good.png")
    (directory / "bad.png").write_bytes(b"invalid PNG")
    assert batch.main(["--coloured-dir", str(directory), "--coloured-count", "3",
                       "--slscropped-count", "0", "--slsfull-count", "0"]) == 1
    rows = read_summary()
    bad = [r for r in rows if r["filename"] == "bad.png"]
    good = [r for r in rows if r["filename"] == "good.png"]
    assert len(bad) == len(good) == 4
    assert all(r["error"] and r["accepted_region_count"] == "" for r in bad)
    assert all(not r["error"] for r in good)
    assert any("smoothing_off" in r["configuration_role"] for r in good)
    output = capsys.readouterr().out
    assert "2/3" in output and "Folder missing" in output


def test_batch_rejects_invalid_sensitivity_before_outputs(workspace):
    with pytest.raises(SystemExit) as error:
        batch.main(["--sensitivity-ks", "2", "0"])
    assert error.value.code == 2
    assert not batch.OUTPUT_DIRECTORY.exists()


def test_batch_never_overwrites_selected_original(workspace):
    path = save_image(batch.OUTPUT_DIRECTORY / "coloured_region_report.png")
    before = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        batch.main(["--coloured-dir", str(batch.OUTPUT_DIRECTORY), "--coloured-count", "1"])
    assert error.value.code == 2
    assert path.read_bytes() == before
