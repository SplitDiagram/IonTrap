"""Inspect candidate bright regions; these are not confirmed ions.

Primary CLI: python -m scripts.inspect_regions --image PATH
Positional PATH is also accepted. Run from the repository root.
uint8 files use existing RGB luminance conversion (alpha ignored), black=0,
scale=255. Other depths and preprocessed 2D .npy arrays keep their intensity
units. Only an explicitly supplied ROI is applied; no resizing is performed.

Background is estimated on the UNSMOOTHED ROI. A float64 working copy is
optionally Gaussian-filtered (reflect boundaries, truncate=4). RegionAnalyzer
then supplies all masks, labels and measurements. Total signal refers to the
working image, summed above the unsmoothed background inside accepted regions.
All boundaries are shown; only the largest 12 regions are numbered to keep
crowded overlays readable. No candidates are excluded from numerical results.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage

from scripts.inspect_background import get_pyplot, load_pixels, prepare_image_pixels
from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.region_analyzer import RegionAnalyzer


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/regions")
INSPECTION_VERSION = "regions-v1"
NUMBERED_REGION_LIMIT = 12
SIGNAL_DEFINITION = "sum(max(working_pixel - unsmoothed_background_median, 0)) over accepted mask"


def add_analysis_arguments(parser):
    parser.add_argument("--feature-config", type=Path, default=Path("config/feature_extraction.json"))
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--threshold-k", type=float)
    parser.add_argument("--min-region-area", type=int)
    parser.add_argument("--gaussian-sigma", type=float, help="Pixels; 0 disables smoothing. Default comes from feature config")


def config_from_args(args):
    config = FeatureExtractionConfig.from_json(args.feature_config)
    for name in ("threshold_k", "min_region_area", "gaussian_sigma"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    config.validate()
    return config


def load_region_pixels(path, roi=None):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        pixels, units = load_pixels(path, roi=roi)
        source_dtype, source_mode = str(pixels.dtype), "2D array"
    else:
        frame = FileImageSource().load(path)
        preprocessing = PreprocessingConfig(intensity_mode="fixed" if frame.pixels.dtype == np.uint8 else "none")
        pixels, units = prepare_image_pixels(frame, preprocessing, roi)
        source_dtype, source_mode = str(frame.pixels.dtype), frame.metadata["original_mode"]
    metadata = {
        "width": pixels.shape[1], "height": pixels.shape[0], "roi": json.dumps(roi),
        "source_dtype": source_dtype, "source_mode": source_mode,
        "input_dtype": str(pixels.dtype), "intensity_scale": units,
    }
    return pixels, metadata


def analyze_pixels(pixels, config):
    config.validate()
    background = BackgroundEstimator().estimate(pixels, config)
    working = pixels.astype(np.float64, copy=True)
    if config.gaussian_sigma > 0:
        working = ndimage.gaussian_filter(working, config.gaussian_sigma, mode="reflect", truncate=4.0)
    stats, diagnostics = RegionAnalyzer().analyze_with_diagnostics(working, background, config)
    return {"pixels": pixels, "working": working, "background": background,
            "stats": stats, "diagnostics": diagnostics, "config": config}


def measurement_record(path, metadata, result):
    config, stats, diagnostics, background = (result[key] for key in ("config", "stats", "diagnostics", "background"))
    candidate_pct = 100 * np.count_nonzero(diagnostics["candidate_mask"]) / diagnostics["candidate_mask"].size
    accepted_pct = 100 * np.count_nonzero(diagnostics["accepted_mask"]) / diagnostics["accepted_mask"].size
    warnings = ["Candidate bright regions only; displayed intensities are not calibrated fluorescence"]
    if diagnostics["zero_noise"]:
        warnings.append("Zero MAD: threshold equals median; smoothing can spread tiny positive residuals")
    if diagnostics["threshold"] > float(result["working"].max()):
        warnings.append("Threshold exceeds maximum working intensity")
    return {
        "source_folder": str(Path(path).parent), "filename": Path(path).name, **metadata,
        "gaussian_sigma": config.gaussian_sigma, "gaussian_mode": "reflect", "gaussian_truncate": 4.0,
        "background_median": background.level, "scaled_mad_noise": background.noise,
        "background_source": "unsmoothed ROI", "threshold_k": config.threshold_k,
        "threshold": diagnostics["threshold"], "min_region_area": config.min_region_area,
        "initial_region_count": stats.region_count + diagnostics["rejected_region_count"],
        "accepted_region_count": stats.region_count, "rejected_region_count": diagnostics["rejected_region_count"],
        "largest_region_area": stats.largest_region_area, "total_bright_area": stats.total_bright_area,
        "total_signal": stats.total_signal, "candidate_pixels_pct": float(candidate_pct),
        "accepted_pixels_pct": float(accepted_pct), "analysis_dtype": str(result["working"].dtype),
        "connectivity": 8, "threshold_comparison": ">", "area_comparison": ">=",
        "signal_definition": SIGNAL_DEFINITION, "feature_version": config.feature_version,
        "inspection_version": INSPECTION_VERSION, "config_json": json.dumps(asdict(config), sort_keys=True),
        "warnings": "; ".join(warnings), "error": "",
    }


def display_limits(pixels):
    low, high = float(pixels.min()), float(pixels.max())
    return (0, 1) if 0 <= low <= high <= 1 else (low, high if high > low else low + 1)


def draw_grayscale(axis, pixels, title):
    low, high = display_limits(pixels)
    axis.imshow(pixels, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    axis.set_title(f"{title}\nDisplay [{low:.3g}, {high:.3g}]", fontsize=10)
    axis.set_xlabel("x (columns)", fontsize=8)
    axis.set_ylabel("y (rows)", fontsize=8)
    axis.tick_params(labelsize=8)


def draw_overlay(axis, result, title="Accepted candidate boundaries"):
    """Render the returned labels; do not label or filter components again."""
    draw_grayscale(axis, result["pixels"], title)
    labels = result["diagnostics"]["labels"]
    if not labels.any():
        axis.set_title(f"{title}\nNo accepted regions", fontsize=10)
        return
    # Thicken outlines for DISPLAY only, so small regions remain visible when
    # the figure is viewed at reduced size. Analysis masks/areas stay unchanged.
    boundary = (labels > 0) & (ndimage.minimum_filter(labels, size=3, mode="constant", cval=0) != labels)
    boundary = ndimage.binary_dilation(boundary, iterations=1)
    from matplotlib.colors import ListedColormap
    axis.imshow(np.ma.masked_where(~boundary, boundary), cmap=ListedColormap(["#00e5ff"]), interpolation="nearest", alpha=0.8)
    areas = np.bincount(labels.ravel())[1:]
    ids = np.argsort(-areas, kind="stable")[:NUMBERED_REGION_LIMIT] + 1
    boxes = ndimage.find_objects(labels)
    for label in ids:
        box = boxes[label - 1]
        points = np.argwhere(labels[box] == label)
        y, x = points[len(points) // 2]
        axis.text(x + box[1].start, y + box[0].start, str(label), color="yellow", fontsize=8,
                  ha="center", va="center", bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.4, "edgecolor": "none"})
    axis.set_title(f"{title}\nAll outlines; IDs on largest {len(ids)}/{len(areas)}", fontsize=10)


def summary_text(record):
    return (
        f'Background median: {record["background_median"]:.6g}\n'
        f'Scaled MAD: {record["scaled_mad_noise"]:.6g}\n'
        f'Threshold: {record["threshold"]:.6g} (k={record["threshold_k"]:g})\n'
        f'Gaussian sigma: {record["gaussian_sigma"]:g} px\n'
        f'Minimum area: {record["min_region_area"]} px\n'
        f'Initial connected: {record["initial_region_count"]}\n'
        f'Accepted: {record["accepted_region_count"]}\n'
        f'Rejected: {record["rejected_region_count"]}\n'
        f'Largest area: {record["largest_region_area"]} px\n'
        f'Total area: {record["total_bright_area"]} px\n'
        f'Total corrected signal: {record["total_signal"]:.6g}\n'
        f'Candidate pixels: {record["candidate_pixels_pct"]:.3f}%\n'
        f'Accepted pixels: {record["accepted_pixels_pct"]:.3f}%'
    )


def save_single_report(path, metadata, result, show=False):
    plt = get_pyplot(show)
    record = measurement_record(path, metadata, result)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    try:
        draw_grayscale(axes[0, 0], result["pixels"], "Unsmoothed grayscale ROI")
        draw_grayscale(axes[0, 1], result["working"], f'Working copy: sigma={record["gaussian_sigma"]:g} px')
        for axis, name, title in ((axes[0, 2], "candidate_mask", "Before area filtering"),
                                  (axes[1, 0], "accepted_mask", "Accepted mask after filtering")):
            axis.imshow(result["diagnostics"][name], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(title)
        draw_overlay(axes[1, 1], result)
        axes[1, 2].set_axis_off()
        axes[1, 2].text(0, 1, summary_text(record) + "\n\nSignal uses the working image.\nBackground uses the unsmoothed ROI.", va="top", fontsize=11)
        fig.suptitle(f"{Path(path).name} — CANDIDATE BRIGHT REGIONS, not confirmed ions\n"
                     f'{metadata["width"]} × {metadata["height"]} px; ROI={metadata["roi"]}; {metadata["intensity_scale"]}\n'
                     "8-connectivity; pixel > threshold; area >= minimum. Displayed intensities only.", fontsize=11)
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=OUTPUT_DIRECTORY, prefix=f"{Path(path).stem}_regions_", suffix=".png", delete=False) as handle:
            output = Path(handle.name)
            try:
                fig.savefig(handle, format="png", dpi=150)
            except Exception:
                output.unlink(missing_ok=True)
                raise
        if show:
            plt.show()
        return output
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, help="Alternative positional image path")
    parser.add_argument("--image", type=Path, help="PNG/JPEG/TIFF or 2D preprocessed .npy")
    parser.add_argument("--show", action="store_true")
    add_analysis_arguments(parser)
    args = parser.parse_args(argv)
    if (args.path is None) == (args.image is None):
        parser.error("Supply exactly one image: --image PATH or positional PATH")
    path = args.image or args.path
    try:
        config = config_from_args(args)
        pixels, metadata = load_region_pixels(path, args.roi)
        result = analyze_pixels(pixels, config)
        output = save_single_report(path, metadata, result, args.show)
        record = measurement_record(path, metadata, result)
    except (OSError, ValueError, TypeError, ImportError, OverflowError, EOFError) as error:
        parser.exit(2, f"error: {error}\n")
    print(summary_text(record))
    print(record["warnings"])
    print(f"Saved report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
