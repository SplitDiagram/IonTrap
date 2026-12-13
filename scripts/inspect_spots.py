"""Inspect candidate peaks and LoG blobs, never experimental class labels.

Run from the repository root: python -m scripts.inspect_spots --image PATH
Uses the existing region inspector's loader: uint8 RGB luminance /255, other
image depths in native units, 2D .npy arrays without further normalisation.
Only an explicit ROI is applied. No resizing or padding is performed.
Background is estimated on the original ROI; peaks use a separately smoothed
float64 copy (reflect, truncate=4). LoG and fitting use the unsmoothed ROI.
Blob circles have radius sqrt(2)*sigma, not a measured physical boundary.
Marker limits affect plotting only; analysis and candidate CSVs are complete.
The central zoom uses the strongest peak in the central half of both image
axes, or the strongest central blob if no such peak exists. This geometric
convention does not identify the trap or a verified ion. The production fit
API exposes width/error only, so no fitted model image is reconstructed here.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from scipy import ndimage

from scripts.inspect_background import get_pyplot
from scripts.inspect_regions import draw_grayscale, load_region_pixels
from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.spot_analyzer import SpotAnalyzer


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/spots")
INSPECTION_VERSION = "spots-v2"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return number


def add_arguments(parser):
    parser.add_argument("--feature-config", type=Path, default=Path("config/feature_extraction.json"))
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    for name in ("gaussian-sigma", "min-peak-prominence", "min-log-response", "blob-min-sigma", "blob-max-sigma", "threshold-k"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--min-peak-distance", type=int)
    parser.add_argument("--peak-baseline-window", type=int, help="Positive odd median-filter window size, independent of peak spacing")
    parser.add_argument("--no-blobs", action="store_true")
    parser.add_argument("--gaussian-fit", action="store_true")
    parser.add_argument("--max-markers", type=positive_int, default=40, help="Strongest markers shown per detector; never limits analysis")
    parser.add_argument("--zoom-radius", type=positive_int, default=32, help="Central zoom half-size in pixels")


def config_from_args(args):
    config = FeatureExtractionConfig.from_json(args.feature_config)
    for field in ("gaussian_sigma", "min_peak_distance", "peak_baseline_window", "min_peak_prominence", "min_log_response", "blob_min_sigma", "blob_max_sigma", "threshold_k"):
        if getattr(args, field) is not None:
            setattr(config, field, getattr(args, field))
    if args.no_blobs:
        config.enable_blob_detection = False
    if args.gaussian_fit:
        config.enable_gaussian_fit = True
    config.validate()
    return config


def analyze_pixels(pixels, config):
    """Call the production API once; times exclude loading and plotting."""
    start = perf_counter()
    config.validate()
    background = BackgroundEstimator().estimate(pixels, config)
    background_end = perf_counter()
    working = pixels.astype(np.float64, copy=True)
    if config.gaussian_sigma:
        working = ndimage.gaussian_filter(working, config.gaussian_sigma, mode="reflect", truncate=4)
    smoothing_end = perf_counter()
    stats, diagnostics = SpotAnalyzer().analyze_with_diagnostics(pixels, working, background, config)
    end = perf_counter()
    return {"pixels": pixels, "working": working, "background": background,
            "stats": stats, "diagnostics": diagnostics, "config": config,
            "timings": {"background_seconds": background_end-start,
                        "smoothing_seconds": smoothing_end-background_end,
                        "spot_analysis_seconds": end-smoothing_end, "processing_seconds": end-start}}


def central_candidate(result):
    height, width = result["pixels"].shape
    for detector in ("peaks", "blobs"):
        for rank, candidate in enumerate(result["diagnostics"][detector], start=1):
            y, x = candidate[:2]
            if height/4 <= y < 3*height/4 and width/4 <= x < 3*width/4:
                return detector, rank, candidate
    return None


def measurement_record(path, metadata, result, role="baseline"):
    config, background, stats = (result[k] for k in ("config", "background", "stats"))
    diagnostics = result["diagnostics"]
    warnings = ["Candidate features only; displayed intensity is not calibrated fluorescence"]
    if background.noise == 0:
        warnings.append("Zero MAD: intensity threshold equals median")
    if config.enable_gaussian_fit and not diagnostics["gaussian_fit_success"]:
        warnings.append("Gaussian fit requested but unavailable (no peak or unsuitable/failed fit)")
    if diagnostics["gaussian_fit_success"]:
        warnings.append("Fit uses strongest peak globally, not necessarily the central candidate; success is solver convergence only")
    endpoints = sum(b[2] in (config.blob_min_sigma, config.blob_max_sigma) for b in diagnostics["blobs"])
    if endpoints:
        warnings.append(f"{endpoints} blobs at a configured sigma endpoint; scale may be unresolved")
    return {"source_folder": str(Path(path).parent), "filename": Path(path).name, **metadata,
            "configuration_role": role, "analysis_dtype": "float64", "background_level": background.level,
            "scaled_mad_noise": background.noise, "background_source": "unsmoothed ROI",
            **asdict(config), **asdict(stats), **result["timings"],
            "intensity_threshold": background.level + config.threshold_k*background.noise,
            "log_response_threshold": max(config.min_log_response, 1e-12),
            "log_scales": json.dumps([config.blob_min_sigma] if config.blob_min_sigma == config.blob_max_sigma else np.linspace(config.blob_min_sigma, config.blob_max_sigma, 6).tolist()),
            "median_window": config.peak_baseline_window,
            "gaussian_fit_success": diagnostics["gaussian_fit_success"],
            "inspection_version": INSPECTION_VERSION, "config_json": json.dumps(asdict(config), sort_keys=True),
            "preprocessing_assumptions": "explicit ROI only; no resize/padding; smoothing reflect/truncate=4; LoG and fit unsmoothed",
            "feature_definitions": "peak=local median contrast; LoG=-sigma^2*GaussianLaplacian; width=mean fitted sigma; error=RMSE/(patch max-median)",
            "warnings": "; ".join(warnings), "error": ""}


def summary_text(record):
    optional = lambda value: "unavailable" if value is None else f"{value:.5g}"
    return (f'Background: {record["background_level"]:.5g}\nMAD noise: {record["scaled_mad_noise"]:.5g}\n'
            f'Intensity threshold: {record["intensity_threshold"]:.5g}\n'
            f'Peaks: {record["peak_count"]}\nMax prominence: {record["max_peak_prominence"]:.5g}\n'
            f'Blobs: {record["blob_count"]}\nLargest sigma: {record["largest_blob_sigma"]:.5g} px\n'
            f'Fit width: {optional(record["spot_width"])}\nFit error: {optional(record["gaussian_fit_error"])}\n'
            f'Smoothing sigma: {record["gaussian_sigma"]:g} px\n'
            f'Distance: {record["min_peak_distance"]} px; prominence: {record["min_peak_prominence"]:g}\n'
            f'Median window: {record["median_window"]}; LoG cutoff: {record["log_response_threshold"]:g}\n'
            f'LoG: {record["enable_blob_detection"]}, sigma {record["blob_min_sigma"]:g}–{record["blob_max_sigma"]:g}\n'
            f'Fit enabled: {record["enable_gaussian_fit"]}\nProcessing: {record["processing_seconds"]:.3f} s')


def draw_candidates(axis, result, detector, max_markers, numbered=True, bounds=None):
    """Draw returned coordinates only; retain full-list ranks after selection."""
    from matplotlib.patches import Circle
    x_limits, y_limits = axis.get_xlim(), axis.get_ylim()
    candidates = list(enumerate(result["diagnostics"][detector], start=1))
    if bounds is not None:
        x1, x2, y1, y2 = bounds
        candidates = [(rank, p) for rank, p in candidates if x1 <= p[1] <= x2 and y1 <= p[0] <= y2]
    shown = candidates[:max_markers]
    for rank, candidate in shown:
        y, x = candidate[:2]
        if detector == "peaks":
            axis.plot(x, y, marker="+", color="#00e5ff", markersize=7, markeredgewidth=1)
        else:
            axis.add_patch(Circle((x, y), np.sqrt(2)*candidate[2], fill=False, edgecolor="#ffb000", linewidth=0.8))
        if numbered:
            axis.annotate(str(rank), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6,
                          color="#00e5ff" if detector == "peaks" else "#ffb000", clip_on=True)
    # Border circles must not expand the image viewport between configurations.
    axis.set_xlim(x_limits)
    axis.set_ylim(y_limits)
    return len(shown), len(candidates)


def draw_detector(axis, result, detector, max_markers):
    draw_grayscale(axis, result["pixels"], "")
    shown, total = draw_candidates(axis, result, detector, max_markers)
    symbol = "cyan +" if detector == "peaks" else "orange circles: r=√2 sigma"
    axis.set_title(f"{detector.title()} ({symbol})\nStrongest {shown}/{total} shown", fontsize=9)


def draw_zoom(axis, result, max_markers, radius):
    candidate = central_candidate(result)
    if candidate is None:
        axis.set_axis_off()
        axis.text(0.05, 0.5, "No candidate in central half of both axes.\nThis does not establish absence of ions.", fontsize=10)
        return
    detector, rank, point = candidate
    y, x = point[:2]
    height, width = result["pixels"].shape
    bounds = (max(-0.5, x-radius), min(width-0.5, x+radius), max(-0.5, y-radius), min(height-0.5, y+radius))
    draw_grayscale(axis, result["pixels"], f"Central zoom: {detector} rank {rank}, (y,x)=({y},{x})")
    for kind in ("peaks", "blobs"):
        draw_candidates(axis, result, kind, max_markers, bounds=bounds)
    axis.set_xlim(bounds[:2])
    axis.set_ylim(bounds[3], bounds[2])


def save_report(path, metadata, result, max_markers=40, zoom_radius=32, show=False):
    plt = get_pyplot(show)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    try:
        draw_grayscale(axes[0, 0], result["pixels"], "Original grayscale ROI")
        draw_grayscale(axes[0, 1], result["working"], "Smoothed copy for peak detection")
        draw_detector(axes[0, 2], result, "peaks", max_markers)
        draw_detector(axes[1, 0], result, "blobs", max_markers)
        draw_zoom(axes[1, 1], result, max_markers, zoom_radius)
        axes[1, 2].set_axis_off()
        axes[1, 2].text(0, 1, summary_text(measurement_record(path, metadata, result)) +
                        "\n\nLoG and fit use original pixels.\nFit targets strongest global peak.\nNo fitted model pixels exposed by API.", va="top", fontsize=10)
        fig.suptitle(f"{Path(path).name} — CANDIDATE IMAGE FEATURES, not verified ion counts\n"
                     f'{metadata["width"]} × {metadata["height"]} px; ROI={metadata["roi"]}; {metadata["intensity_scale"]}', fontsize=10)
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=OUTPUT_DIRECTORY, prefix=Path(path).stem + "_spots_", suffix=".png", delete=False) as handle:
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
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        pixels, metadata = load_region_pixels(args.image, args.roi)
        result = analyze_pixels(pixels, config)
        output = save_report(args.image, metadata, result, args.max_markers, args.zoom_radius, args.show)
        record = measurement_record(args.image, metadata, result)
    except (OSError, ValueError, TypeError, ImportError, OverflowError, EOFError) as error:
        parser.exit(2, f"error: {error}\n")
    print(summary_text(record))
    print(record["warnings"])
    print(f"Saved report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
