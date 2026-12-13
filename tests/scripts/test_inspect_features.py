"""Portable evidence-tool checks using only synthetic temporary inputs."""

import csv
from dataclasses import asdict
import json

import numpy as np
from PIL import Image
import pytest

from scripts import inspect_features as single
from scripts import inspect_features_batch as batch
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.classification_system.feature_extraction.image_features import ImageFeatures


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/"config").mkdir()
    (tmp_path/"config/feature_extraction.json").write_text("{}", encoding="utf-8")
    return tmp_path


def pixels():
    y, x = np.indices((40, 52))
    return (0.1+0.7*np.exp(-((y-20)**2+(x-26)**2)/8)).astype(np.float32)


def save_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((pixels()*255).astype(np.uint8)).save(path)
    return path


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".tiff", ".npy"])
def test_formats_scaling_roi_and_file_preservation(workspace, suffix):
    path = workspace/("source"+suffix)
    if suffix == ".npy":
        np.save(path, pixels().astype(">f8")*1024)
    elif suffix == ".tiff":
        Image.fromarray((pixels()*4096).astype(">u2")).save(path)
    else:
        save_image(path)
    before = path.read_bytes()
    frame, metadata = single.load_prepared(path, (15, 10, 20, 18))
    assert frame.shape == (18, 20) and frame.pixels.dtype == np.float32
    assert frame.roi == (15, 10, 20, 18)
    assert frame.pixels.max() > 255 if suffix in (".npy", ".tiff") else frame.pixels.max() <= 1
    assert not metadata["resize_applied"] and not metadata["padding_applied"]
    assert metadata["prior_padding"] == metadata["prior_resize"] == "unknown"
    assert path.read_bytes() == before
    if suffix == ".npy":
        np.testing.assert_array_equal(frame.pixels, (pixels()*1024)[10:28, 15:35])
        assert metadata["preprocessing_version"] == "unknown-source-npy"


def test_rgb_luminance_uses_existing_scaling_and_no_resize(workspace):
    path = workspace/"red.png"
    rgb = np.zeros((7, 9, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    Image.fromarray(rgb).save(path)
    frame, _ = single.load_prepared(path)
    assert frame.shape == (7, 9)
    np.testing.assert_allclose(frame.pixels, 0.299, atol=1e-7)


def test_npy_float32_rounding_is_recorded_without_normalising(workspace):
    path = workspace/"prepared.npy"
    values = np.full((3, 5), 1234.123456789, dtype=np.float64)
    np.save(path, values)
    frame, metadata = single.load_prepared(path, preprocessing_version="prep-v7", prior_resize="yes", prior_padding="yes")
    np.testing.assert_array_equal(frame.pixels, values.astype(np.float32))
    assert metadata["float32_rounding"]
    assert metadata["preprocessing_version"] == "prep-v7"
    assert metadata["prior_resize"] == metadata["prior_padding"] == "yes"


@pytest.mark.parametrize("values", [np.array([[np.nan]]), np.array([[np.inf]]), np.array([[1e100]]),
    np.array([[1j]]), np.array([[True]]), np.array([["x"]]), np.zeros((0, 2)), np.zeros((2, 2, 3))])
def test_invalid_npy_is_rejected_before_reports(workspace, values, capsys):
    path = workspace/"bad.npy"
    np.save(path, values)
    with pytest.raises(SystemExit) as caught:
        single.main(["--image", str(path)])
    assert caught.value.code == 2 and "error:" in capsys.readouterr().err
    assert not single.OUTPUT_DIRECTORY.exists()


def test_tool_calls_actual_coordinator_and_uses_returned_arrays(workspace, monkeypatch):
    frame, _ = single.load_prepared(save_image(workspace/"input.png"))
    config = FeatureExtractionConfig()
    calls = []
    real = ImageFeatureExtractor.extract_with_diagnostics
    def extract(self, supplied):
        assert supplied is frame
        answer = real(self, supplied)
        calls.append(answer)
        return answer
    monkeypatch.setattr(ImageFeatureExtractor, "extract_with_diagnostics", extract)
    result = single.analyze_prepared(frame, config)
    assert len(calls) == 1
    assert result["features"] is calls[0][0] and result["diagnostics"] is calls[0][1]
    np.testing.assert_array_equal(result["vector"], result["features"].to_vector())
    plt = single.get_pyplot()
    fig, axes = plt.subplots(1, 2)
    try:
        single.draw_regions(axes[0], result)
        single.draw_spots(axes[1], result, "peaks", 1)
        for axis in axes:
            np.testing.assert_array_equal(axis.images[0].get_array(), result["diagnostics"]["original_image"])
        assert len(result["diagnostics"]["spots"]["peaks"]) == result["features"].spots.peak_count
    finally:
        plt.close(fig)


def test_single_cli_eight_panels_json_schema_and_all_overrides(workspace, monkeypatch):
    path = save_image(workspace/"input.png")
    before = path.read_bytes()
    from matplotlib.figure import Figure
    saved, axes_counts = Figure.savefig, []
    def save(figure, *args, **kwargs):
        axes_counts.append(len(figure.axes))
        return saved(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", save)
    assert single.main(["--image", str(path), "--roi", "10", "8", "30", "28", "--gaussian-sigma", "0",
        "--threshold-k", "3", "--min-region-area", "2", "--min-peak-distance", "3",
        "--peak-baseline-window", "13", "--min-peak-prominence", "0.025", "--min-log-response", "0.02",
        "--blob-min-sigma", "1", "--blob-max-sigma", "4", "--no-blobs", "--gaussian-fit",
        "--max-markers", "1"]) == 0
    assert axes_counts == [8]
    data = json.loads(next(single.OUTPUT_DIRECTORY.glob("*.json")).read_text())
    assert data["feature_names"] == list(ImageFeatures.FEATURE_NAMES)
    assert len(data["feature_vector"]) == 13 and data["dtype"] == "float32"
    assert data["config"]["peak_baseline_window"] == 13
    assert data["config"]["min_log_response"] == 0.02
    assert data["config"]["enable_blob_detection"] is False
    assert data["record"]["width"] == 30 and data["record"]["height"] == 28
    assert path.read_bytes() == before
    with Image.open(next(single.OUTPUT_DIRECTORY.glob("*.png"))) as report:
        assert report.width > 2000 and report.height > 1000


def test_json_missing_optional_values_are_strict_null(workspace):
    path = workspace/"uniform.npy"
    np.save(path, np.zeros((5, 7), dtype=np.float32))
    frame, metadata = single.load_prepared(path)
    result = single.analyze_prepared(frame, FeatureExtractionConfig())
    record = single.measurement_record(path, metadata, result)
    output = workspace/"record.json"
    single.save_json(output, record, result)
    text = output.read_text()
    assert "NaN" not in text.replace("NaN in NumPy", "")
    data = json.loads(text)
    assert data["feature_vector"][-2:] == [None, None]
    assert data["record"]["signal_to_noise_available"] is False


def test_sensitivity_changes_one_setting_at_a_time():
    config = FeatureExtractionConfig()
    trials = batch.sensitivity_settings(config)
    assert len(trials) == 11
    assert asdict(trials[0][1]) == asdict(config)
    changed = []
    for _, trial in trials[1:]:
        differences = [k for k, v in asdict(config).items() if getattr(trial, k) != v]
        assert len(differences) == 1
        changed.extend(differences)
    assert set(changed) == {"gaussian_sigma", "threshold_k", "min_region_area", "min_peak_prominence",
        "peak_baseline_window", "min_peak_distance", "min_log_response", "enable_blob_detection", "enable_gaussian_fit"}


def test_sensitivity_roi_tracks_central_candidate_and_source_offsets():
    row = {"metadata": {"roi": "[100, 200, 400, 300]"}, "result": {"diagnostics": {
        "original_image": np.zeros((300, 400)),
        "spots": {"peaks": [(10, 10, 1), (200, 280, 0.8), (180, 270, 0.4)], "blobs": []}}}}
    assert batch.selected_roi(row, 80) == (330, 340, 80, 80)
    assert batch.selected_roi(row, 80, corner=True) == (100, 420, 80, 80)
    row["result"]["diagnostics"]["spots"]["peaks"] = []
    assert batch.selected_roi(row, 80) == (260, 310, 80, 80)


def test_batch_sorted_reports_separate_sensitivity_and_aligned_vectors(workspace):
    folder = workspace/"examples"
    paths = [save_image(folder/name) for name in ("z.png", "a.png")]
    before = {p: p.read_bytes() for p in paths}
    assert batch.main(["--coloured-dir", str(folder), "--coloured-count", "1", "--slscropped-count", "0",
                       "--slsfull-count", "0", "--sensitivity-size", "32", "--max-markers", "1"]) == 0
    with (batch.OUTPUT_DIRECTORY/"feature_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["filename"] == "a.png" and rows[0]["error"] == ""
    with (batch.OUTPUT_DIRECTORY/"feature_sensitivity.csv").open() as handle:
        sensitivity = list(csv.DictReader(handle))
    assert len(sensitivity) == 11 and all(not r["error"] for r in sensitivity)
    matrix = np.load(batch.OUTPUT_DIRECTORY/"feature_vectors.npy", allow_pickle=False)
    assert matrix.shape == (1, 13) and matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix[0], np.array([float(rows[0][n]) for n in ImageFeatures.FEATURE_NAMES], dtype=np.float32))
    schema = json.loads((batch.OUTPUT_DIRECTORY/"feature_schema.json").read_text())
    assert schema["rows"][0]["summary_row"] == 0 and schema["rows"][0]["source_id"].endswith("a.png")
    assert all(p.read_bytes() == before[p] for p in paths)
    for key, _, _ in batch.GROUPS:
        for suffix in ("report", "sensitivity"):
            with Image.open(batch.OUTPUT_DIRECTORY/f"{key}_feature_{suffix}.png") as report:
                assert report.format == "PNG"


def test_failed_input_is_recorded_without_zero_evidence_and_valid_rows_continue(workspace):
    folder = workspace/"examples"
    save_image(folder/"z_good.png")
    (folder/"a_bad.png").write_bytes(b"invalid PNG")
    assert batch.main(["--coloured-dir", str(folder), "--coloured-count", "3", "--skip-sensitivity"]) == 1
    with (batch.OUTPUT_DIRECTORY/"feature_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 and rows[0]["error"] and rows[0]["peak_count"] == ""
    assert not rows[1]["error"]
    schema = json.loads((batch.OUTPUT_DIRECTORY/"feature_schema.json").read_text())
    assert schema["rows"][0]["summary_row"] == 1


def test_batch_source_collision_is_rejected(workspace):
    source = save_image(batch.OUTPUT_DIRECTORY/"coloured_feature_report.png")
    before = source.read_bytes()
    with pytest.raises(SystemExit) as caught:
        batch.main(["--coloured-dir", str(batch.OUTPUT_DIRECTORY), "--coloured-count", "1"])
    assert caught.value.code == 2 and source.read_bytes() == before


@pytest.mark.parametrize("extra", [["--peak-baseline-window", "4"], ["--min-log-response", "-1"],
                                   ["--min-region-area", "0"], ["--roi", "999", "0", "2", "2"]])
def test_invalid_settings_do_not_create_reports(workspace, extra):
    path = save_image(workspace/"input.png")
    with pytest.raises(SystemExit) as caught:
        single.main(["--image", str(path)]+extra)
    assert caught.value.code == 2 and not single.OUTPUT_DIRECTORY.exists()
