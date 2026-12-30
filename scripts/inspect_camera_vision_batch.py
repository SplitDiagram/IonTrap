"""Inspect up to three saved screenshots per folder without assigning labels."""

import argparse
from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.services.image_display_processor import ImageDisplayProcessor
from src.services.vision_service import VisionService


OUTPUT = Path("data/processed/diagnostics/camera_vision")
FOLDERS = (Path("data/raw/SLSFull"), Path("data/raw/Coloured"))


def display_bounds(channels, scale):
    low, high = np.percentile(channels, [1, 99.9])
    if high <= low:
        low, high = channels.min(), channels.max()
    if high <= low:
        return 0.0, scale
    return float(low), float(high)


def save_figure(path, title, standard, stretched, counts, edges, low, high, scale):
    figure = Figure(figsize=(16, 5), layout="constrained")
    figure.suptitle(title, fontsize=14)
    normal, adjusted, histogram = figure.subplots(1, 3)
    for axis, pixels, caption in [
        (normal, standard, f"Standard · 0 to {scale:g}"),
        (adjusted, stretched, f"Stretched · {low:.2f} to {high:.2f}"),
    ]:
        axis.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(caption)
        axis.set_axis_off()
    histogram.stairs(counts, edges, fill=True, color="#247080", alpha=0.8)
    histogram.axvline(low, color="#151927", linestyle="--", label=f"Black {low:.2f}")
    histogram.axvline(high, color="#c24d24", linestyle="--", label=f"White {high:.2f}")
    histogram.set(title="Raw luminance" if standard.ndim == 3 else "Raw intensity",
                  xlabel="Intensity", ylabel="Pixels (log scale)", yscale="log")
    histogram.legend()
    figure.savefig(path, dpi=130)
    figure.clear()


def inspect_capture(folder, capture, feature_config, scale_override):
    raw = capture.pixels
    saved = raw.copy()
    metadata = deepcopy(capture.metadata)
    if raw.dtype == np.uint8:
        scale = 255.0
    elif scale_override is not None:
        scale = scale_override
    else:
        raise ValueError(f"{raw.dtype} requires an explicit --non8-scale for this acquisition")
    config = PreprocessingConfig(signal_scale=scale)
    service = VisionService(ImagePreprocessor(config), ImageFeatureExtractor(feature_config))
    before = service.analyze(capture)
    vector = before.to_vector()
    channels = raw[:, :, :3] if raw.ndim == 3 else raw
    low, high = display_bounds(channels, scale)
    standard = ImageDisplayProcessor.stretch(raw, 0, scale)
    stretched = ImageDisplayProcessor.stretch(raw, low, high)
    counts, edges = ImageDisplayProcessor.histogram(raw)
    after = service.analyze(capture)
    if counts.sum() != raw.shape[0] * raw.shape[1]:
        raise ValueError("Histogram pixel count mismatch")
    preserved = raw.dtype == saved.dtype and np.array_equal(capture.pixels, saved)
    independent = (np.array_equal(vector, after.to_vector(), equal_nan=True)
                   and before.feature_version == after.feature_version
                   and before.quality_flags == after.quality_flags)
    figure_name = f"{folder.name}_{capture.source_id}.png"
    save_figure(OUTPUT / figure_name, f"{folder.name} / {capture.source_id}",
                standard, stretched, counts, edges, low, high, scale)
    return {
        "source_filename": capture.source_id, "source_directory": folder.as_posix(),
        "shape": str(saved.shape), "dtype": str(saved.dtype),
        "raw_min": saved.min(), "raw_max": saved.max(),
        "signal_scale": scale, "roi": json.dumps(config.roi),
        "preprocessing": json.dumps(asdict(config)), "metadata": json.dumps(metadata),
        "black_point": low, "white_point": high, "feature_version": before.feature_version,
        "quality_flags": json.dumps(before.quality_flags),
        **dict(zip(before.FEATURE_NAMES, vector, strict=True)),
        "raw_preserved": preserved, "metadata_preserved": metadata == capture.metadata,
        "vision_independent": independent, "display_changed": not np.array_equal(standard, stretched),
        "figure": figure_name,
    }


def write_report(rows, notes):
    with (OUTPUT / "camera_vision_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    formats = sorted({Path(row["source_filename"]).suffix.lower() + " " + row["dtype"] for row in rows})
    lines = [
        "# Camera and vision inspection", "",
        f"Inspected {len(rows)} unlabelled playback images. Formats: {', '.join(formats)}.",
        *notes, "",
        "The simulator reports file playback, filename, array shape and dtype. Exposure and gain "
        "are unknown. Capture time is playback time. These screenshots may already include display processing.",
        "",
        "Analysis uses the full frame, fixed normalisation with black level 0 and 160 × 160 output. "
        "The scale of 255 describes 8-bit screenshot codes only. Other formats require an explicit "
        "acquisition scale. Feature settings come from config/feature_extraction.json.",
        "",
        "Standard rendering uses zero to the signal scale. Stretching uses the 1st and 99.9th percentiles "
        "of visible channels, falling back to extrema and then standard bounds. The same bounds apply "
        "individually to R, G and B. The histogram counts each pixel once using luminance "
        "(0.299 R + 0.587 G + 0.114 B). Alpha is ignored in both displays and the histogram.",
        "",
        "| Source | Black–white | Background | Peaks | Blobs | Flags |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| [{row['source_filename']}](<{row['figure']}>) "
                     f"| {row['black_point']:.2f}–{row['white_point']:.2f} "
                     f"| {row['background_level']:.5g} | {row['peak_count']:g} "
                     f"| {row['blob_count']:g} | {row['quality_flags']} |")
    lines.append("")
    for field, title in [
        ("raw_preserved", "Raw arrays unchanged"), ("metadata_preserved", "Metadata unchanged"),
        ("display_changed", "Renderings differed"),
        ("vision_independent", "Identical vectors, NaN positions, versions and flags"),
    ]:
        lines.append(f"- {title}: {sum(row[field] for row in rows)}/{len(rows)}")
    lines.extend([
        "", "Counts describe image features only. Screenshots can include borders and annotations. "
        "Unavailable measurements remain NaN. No labels were assigned.",
        "", "## Integration review", "",
        "The camera converts palette data to RGB. Unlike FileImageSource it ignores EXIF orientation, "
        "rejects bilevel and LA images and can pass CMYK as RGBA. Convert unsupported Pillow modes "
        "to RGB before analysis or reject them explicitly. Decide on a common orientation before using saved ROIs.",
        "", "A future ZWO adapter can initialise fixed settings and start video in connect, return an "
        "owned frame in capture_image and stop and release resources in disconnect. Use a single "
        "acquisition owner for GUI preview and observation capture. Copy reusable buffers before "
        "the next read. Record UTC time with its origin, frame ID, actual gain, exposure, pixel "
        "format, effective bit depth and ROI. Handle Bayer data explicitly. Propagate timeouts "
        "and disconnections and avoid returning a stale frame as a fresh observation.",
    ])
    (OUTPUT / "camera_vision_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non8-scale", type=float, help="Known signal scale for non-uint8 inputs")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    feature_config = FeatureExtractionConfig.from_json("config/feature_extraction.json")
    rows, notes = [], []
    for folder in FOLDERS:
        camera = SimulatedCameraAdapter(folder)
        try:
            camera.connect()
        except (FileNotFoundError, ValueError) as error:
            print(error)
            notes.append(str(error))
            continue
        try:
            for _ in range(3):
                try:
                    capture = camera.capture_image()
                except StopIteration:
                    break
                row = inspect_capture(folder, capture, feature_config, args.non8_scale)
                rows.append(row)
                print(folder.name, capture.source_id, row["shape"], row["dtype"])
        finally:
            camera.disconnect()
    if not rows:
        raise SystemExit("No supported images available")
    write_report(rows, notes)
    print(f"Saved {len(rows)} inspections to {OUTPUT}")
    if not all(row["raw_preserved"] and row["metadata_preserved"] and row["vision_independent"]
               for row in rows):
        raise SystemExit("Preservation or analysis mismatch. See the summary CSV.")


if __name__ == "__main__":
    main()
