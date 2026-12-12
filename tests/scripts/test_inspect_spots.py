"""Focused inspection checks with synthetic arrays and temporary files."""

import csv
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from scripts import inspect_spots as single
from scripts import inspect_spots_batch as batch
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/feature_extraction.json").write_text("{}", encoding="utf-8")
    return tmp_path


def synthetic():
    y, x = np.indices((48, 64))
    image = np.full((48, 64), 0.1)
    for cy, cx in ((16, 20), (32, 45)):
        image += 0.6*np.exp(-((y-cy)**2+(x-cx)**2)/8)
    return image


def save_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((synthetic()*255).astype(np.uint8)).save(path)
    return path


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".tiff", ".npy"])
def test_loader_formats_roi_scaling_and_original_preservation(workspace, suffix):
    path = workspace / ("input" + suffix)
    if suffix == ".npy":
        np.save(path, synthetic().astype(">f8")*1024)
    elif suffix == ".tiff":
        Image.fromarray((synthetic()*4096).astype(">u2")).save(path)
    else:
        save_image(path)
    before = path.read_bytes()
    pixels, metadata = single.load_region_pixels(path, (10, 8, 20, 16))
    assert pixels.shape == (16, 20)
    assert json.loads(metadata["roi"]) == [10, 8, 20, 16]
    assert pixels.max() > 255 if suffix in (".npy", ".tiff") else pixels.max() <= 1
    assert path.read_bytes() == before


def test_unsmoothed_background_log_fit_and_separate_working_copy():
    pixels = synthetic()
    before = pixels.copy()
    cfg = FeatureExtractionConfig(enable_gaussian_fit=True)
    original = single.analyze_pixels(pixels, replace(cfg, gaussian_sigma=0))
    smooth = single.analyze_pixels(pixels, replace(cfg, gaussian_sigma=2))
    assert smooth["background"] == original["background"] == BackgroundEstimator().estimate(pixels, cfg)
    assert smooth["diagnostics"]["blobs"] == original["diagnostics"]["blobs"]
    assert smooth["stats"].spot_width == pytest.approx(2, abs=0.1)
    assert not np.shares_memory(pixels, smooth["working"])
    assert not np.array_equal(pixels, smooth["working"])
    np.testing.assert_array_equal(pixels, before)
    assert all(value >= 0 for value in smooth["timings"].values())


def test_marker_limit_does_not_truncate_analysis_or_candidate_csv():
    result = single.analyze_pixels(synthetic(), FeatureExtractionConfig())
    plt = single.get_pyplot()
    fig, ax = plt.subplots()
    try:
        shown, total = single.draw_candidates(ax, result, "peaks", 1)
        assert shown == 1 and total == result["stats"].peak_count == 2
        metadata = {"roi": "[10, 20, 64, 48]"}
        from pathlib import Path
        rows = list(batch.candidate_records(Path("input.png"), metadata, result, "baseline"))
        assert len(rows) == result["stats"].peak_count + result["stats"].blob_count
        assert all(row["source_y"] == row["y"]+20 and row["source_x"] == row["x"]+10 for row in rows)
    finally:
        plt.close(fig)


def test_central_zoom_uses_full_candidates_not_only_strongest_global_marker():
    result = {"pixels": np.zeros((80, 100)), "diagnostics": {"peaks": [(2, 3, 1.0), (40, 60, 0.2)], "blobs": []}}
    assert single.central_candidate(result) == ("peaks", 2, (40, 60, 0.2))
    result["diagnostics"]["peaks"] = []
    result["diagnostics"]["blobs"] = [(40, 60, 3, 0.1)]
    assert single.central_candidate(result)[0] == "blobs"
    result["diagnostics"]["blobs"] = []
    assert single.central_candidate(result) is None


def test_single_cli_options_six_panels_and_input_unchanged(workspace, monkeypatch, capsys):
    path = save_image(workspace / "input.png")
    before = path.read_bytes()
    from matplotlib.figure import Figure
    saved = Figure.savefig
    counts = []
    def save(figure, *args, **kwargs):
        counts.append(len(figure.axes))
        return saved(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", save)
    assert single.main(["--image", str(path), "--gaussian-sigma", "2", "--min-peak-distance", "3",
                        "--min-peak-prominence", "0.025", "--blob-min-sigma", "1", "--blob-max-sigma", "4",
                        "--no-blobs", "--gaussian-fit", "--max-markers", "1"]) == 0
    assert counts == [6]
    with Image.open(next(single.OUTPUT_DIRECTORY.glob("*.png"))) as report:
        assert report.format == "PNG" and report.width > 1000
    output = capsys.readouterr().out
    assert "Blobs: 0" in output and "Fit enabled: True" in output
    assert path.read_bytes() == before


@pytest.mark.parametrize("extra", [["--gaussian-sigma", "-1"], ["--min-peak-distance", "0"], ["--max-markers", "0"], ["--roi", "100", "0", "3", "3"]])
def test_invalid_cli_arguments_are_clear_and_create_no_report(workspace, extra, capsys):
    path = save_image(workspace / "input.png")
    with pytest.raises(SystemExit) as error:
        single.main(["--image", str(path)] + extra)
    assert error.value.code == 2 and "error:" in capsys.readouterr().err
    assert not single.OUTPUT_DIRECTORY.exists()


def test_batch_reports_sensitivity_full_counts_and_sorted_selection(workspace):
    folder = workspace / "examples"
    paths = [save_image(folder / name) for name in ("z.png", "a.png")]
    before = {p: p.read_bytes() for p in paths}
    assert batch.main(["--coloured-dir", str(folder), "--coloured-count", "1",
                       "--slscropped-count", "0", "--slsfull-count", "0", "--max-markers", "1",
                       "--sensitivity-size", "32"]) == 0
    with (batch.OUTPUT_DIRECTORY / "spot_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 11 and all(row["filename"] == "a.png" and not row["error"] for row in rows)
    assert sum(row["configuration_role"] == "baseline" for row in rows) == 1
    assert {float(row["gaussian_sigma"]) for row in rows} == {0, 1, 2}
    assert {row["enable_blob_detection"] for row in rows} == {"True", "False"}
    assert all(json.loads(row["config_json"])["min_peak_distance"] == int(row["min_peak_distance"]) for row in rows)
    with (batch.OUTPUT_DIRECTORY / "spot_candidates.csv").open() as handle:
        candidates = list(csv.DictReader(handle))
    for row in rows:
        matched = [c for c in candidates if c["configuration_role"] == row["configuration_role"]]
        assert len(matched) == int(row["peak_count"]) + int(row["blob_count"])
    for key, _, _ in batch.GROUPS:
        for suffix in ("report", "sensitivity"):
            with Image.open(batch.OUTPUT_DIRECTORY / f"{key}_spot_{suffix}.png") as report:
                assert report.format == "PNG"
    assert all(p.read_bytes() == before[p] for p in paths)


def test_bad_file_shortage_and_missing_folders_do_not_stop_batch(workspace, capsys):
    folder = workspace / "examples"
    save_image(folder / "good.png")
    (folder / "bad.png").write_bytes(b"bad PNG")
    assert batch.main(["--coloured-dir", str(folder), "--coloured-count", "3", "--skip-sensitivity"]) == 1
    with (batch.OUTPUT_DIRECTORY / "spot_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 and rows[0]["filename"] == "bad.png"
    assert rows[0]["error"] and rows[0]["peak_count"] == ""
    assert not rows[1]["error"]
    assert "2/3" in capsys.readouterr().out


def test_batch_cannot_overwrite_a_selected_source(workspace):
    path = save_image(batch.OUTPUT_DIRECTORY / "coloured_spot_report.png")
    before = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        batch.main(["--coloured-dir", str(batch.OUTPUT_DIRECTORY), "--coloured-count", "1"])
    assert error.value.code == 2 and path.read_bytes() == before
