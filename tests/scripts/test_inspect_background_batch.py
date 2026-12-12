"""Focused batch-report checks using small temporary synthetic images only."""

import csv

import numpy as np
from PIL import Image
import pytest

from scripts import inspect_background_batch as batch
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/feature_extraction.json").write_text("{}", encoding="utf-8")
    # Batch analysis must not inherit a shared ROI or image-specific scaling.
    (tmp_path / "config/preprocessing.json").write_text(
        '{"roi": [999, 999, 1, 1], "black_level": 100, "signal_scale": 1}', encoding="utf-8",
    )
    return tmp_path


def save_image(path, value=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((4, 6), value, dtype=np.uint8)
    pixels[0, 0] = 200
    Image.fromarray(pixels).save(path)
    return path


def read_summary():
    with (batch.OUTPUT_DIRECTORY / "background_summary.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_selection_is_sorted_limited_nonrecursive_and_supports_image_formats(workspace):
    folder = workspace / "images"
    for name in ("d.tiff", "c.jpeg", "b.JPG", "a.PNG"):
        save_image(folder / name)
    save_image(folder / "nested/hidden.png")
    (folder / "ignore.txt").write_text("not an image", encoding="utf-8")

    selected, notice = batch.select_images(folder, 3)
    assert [p.name for p in selected] == ["a.PNG", "b.JPG", "c.jpeg"]
    assert not notice
    selected, notice = batch.select_images(folder, 6)
    assert len(selected) == 4
    assert "4/6" in notice


def test_analysis_uses_fixed_luminance_scale_full_image_and_exact_statistics(workspace):
    path = workspace / "colours.png"
    pixels = np.array([[[0, 0, 0], [255, 0, 0]], [[0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    before = path.read_bytes()

    row = batch.analyse_image(path, FeatureExtractionConfig(), [2, 4, 6])
    record = row["record"]

    expected = np.array([[0, 0.299], [0.587, 0.114]])
    np.testing.assert_allclose(row["pixels"], expected, atol=1e-7)
    assert (record["width"], record["height"]) == (2, 2)
    assert record["source_dtype"] == "uint8"
    assert record["analysis_dtype"] == "float32"
    assert record["background_median"] == pytest.approx(0.2065, abs=1e-7)
    assert record["raw_mad"] == pytest.approx(0.1495, abs=1e-7)
    assert record["scaled_mad_noise"] == pytest.approx(0.1495 * 1.4826, abs=1e-7)
    assert record["mean"] == pytest.approx(0.25, abs=1e-7)
    assert record["std"] == pytest.approx(expected.std(), abs=1e-7)
    assert record["threshold_k_2"] == pytest.approx(0.2065 + 2 * 0.1495 * 1.4826, abs=1e-6)
    assert record["above_pct_k_2"] == 0
    assert not record["error"]
    assert path.read_bytes() == before
    assert batch.display_scales([row])[record["intensity_scale"]][:2] == (0, 1)


def test_uint16_tiff_retains_native_units_and_warns_about_scale(workspace):
    path = workspace / "high_depth.tiff"
    pixels = np.array([[0, 1024], [4096, 65535]], dtype=np.uint16)
    Image.fromarray(pixels).save(path)

    row = batch.analyse_image(path, FeatureExtractionConfig(), [2])

    np.testing.assert_array_equal(row["pixels"], pixels)
    assert row["record"]["background_median"] == 2560
    assert "not comparable" in row["record"]["warnings"]
    assert row["record"]["intensity_scale"] == "native units (unscaled)"


def test_default_batch_creates_three_reports_and_thirteen_csv_rows(workspace, capsys):
    originals = {}
    for _, folder, count in batch.GROUPS:
        for index in reversed(range(count + 1)):
            path = save_image(workspace / "data/raw" / folder / f"{index:02d}.png", value=10 + index)
            originals[path] = path.read_bytes()

    assert batch.main([]) == 0

    rows = read_summary()
    assert len(rows) == 13
    for key, folder, count in batch.GROUPS:
        subset = [r for r in rows if r["source_folder"] == f"data/raw/{folder}"]
        assert [r["filename"] for r in subset] == [f"{i:02d}.png" for i in range(count)]
        report = batch.OUTPUT_DIRECTORY / f"{key}_background_report.png"
        with Image.open(report) as figure:
            assert figure.format == "PNG"
            assert figure.height > count * 400
    for record in rows:
        assert record["error"] == ""
        assert float(record["raw_mad"]) == float(record["scaled_mad_noise"]) == 0
        assert "MAD is zero despite variation" in record["warnings"]
        for k in (2, 4, 6):
            assert float(record[f"threshold_k_{k}"]) == float(record["background_median"])
            assert float(record[f"above_pct_k_{k}"]) == pytest.approx(100 / 24)
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert "Displayed intensities only" in capsys.readouterr().out


def test_overrides_shortages_missing_folders_and_corrupt_files_are_reported(workspace, capsys):
    folder = workspace / "custom"
    save_image(folder / "good.png")
    (folder / "bad.png").write_bytes(b"not a PNG")

    result = batch.main(["--coloured-dir", str(folder), "--coloured-count", "3",
                         "--slsfull-count", "0", "--threshold-ks"])

    assert result == 1  # A corrupt image is reported, while the other image succeeds.
    rows = read_summary()
    assert [r["filename"] for r in rows] == ["bad.png", "good.png"]
    assert rows[0]["error"]
    assert rows[0]["background_median"] == ""
    assert not rows[1]["error"]
    assert not any(key.startswith("threshold_") for key in rows[1])
    assert len(list(batch.OUTPUT_DIRECTORY.glob("*_background_report.png"))) == 3
    output = capsys.readouterr().out
    assert "2/3" in output and "Folder missing" in output and "FAILED" in output


@pytest.mark.parametrize("arguments", [
    ["--coloured-count", "-1"], ["--threshold-ks", "nan"], ["--threshold-ks", "2", "2"],
])
def test_invalid_arguments_fail_before_writing_reports(workspace, arguments):
    with pytest.raises(SystemExit) as error:
        batch.main(arguments)
    assert error.value.code == 2
    assert not batch.OUTPUT_DIRECTORY.exists()


def test_selected_source_cannot_be_overwritten_by_a_report(workspace):
    source = save_image(batch.OUTPUT_DIRECTORY / "coloured_background_report.png")
    before = source.read_bytes()

    with pytest.raises(SystemExit) as error:
        batch.main(["--coloured-dir", str(batch.OUTPUT_DIRECTORY), "--coloured-count", "1"])

    assert error.value.code == 2
    assert source.read_bytes() == before
