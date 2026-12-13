"""Batch spot diagnostics, with complete counts and candidate CSVs.

Run: python -m scripts.inspect_spots_batch
Main reports use sorted full images (or an explicitly requested --roi).
Sensitivity trials use at most three smaller, explicitly recorded ROIs:
second Coloured image (compact central example) or first available; first
SLSCropped; first SLSFull. Centre crops are used for Coloured/SLSCropped,
bottom-left for scattering-heavy SLSFull. Default crop size is 384 pixels.
Sensitivity backgrounds are re-estimated on those crops; compare variants
within each crop, not counts directly against the full-image baseline.
Settings vary one at a time. Peak baseline window and LoG response cutoff stay
fixed at their configured values during the existing sensitivity trials.
No automatic resizing or candidate truncation.
Reruns replace derived reports under data/processed/diagnostics/spot_batch.
"""

import argparse
import csv
from dataclasses import asdict, fields, replace
import json
from pathlib import Path
import textwrap
from time import perf_counter

from scripts.inspect_background import get_pyplot
from scripts.inspect_background_batch import GROUPS, nonnegative_count, select_images
from scripts.inspect_spots import (
    INSPECTION_VERSION, add_arguments, analyze_pixels, config_from_args,
    draw_candidates, draw_detector, draw_grayscale, load_region_pixels,
    measurement_record, positive_int, summary_text,
)
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_features import SpotStats


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/spot_batch")
CSV_FIELDS = [
    "source_folder", "filename", "width", "height", "roi", "source_dtype", "source_mode",
    "input_dtype", "intensity_scale", "analysis_dtype", "configuration_role", "background_level",
    "scaled_mad_noise", "background_source",
] + [f.name for f in fields(FeatureExtractionConfig)] + [f.name for f in fields(SpotStats)] + [
    "background_seconds", "smoothing_seconds", "spot_analysis_seconds", "processing_seconds",
    "intensity_threshold", "log_response_threshold", "log_scales", "median_window",
    "gaussian_fit_success", "inspection_version", "config_json", "preprocessing_assumptions",
    "feature_definitions", "warnings", "error",
]
CANDIDATE_FIELDS = ["source_folder", "filename", "configuration_role", "roi", "detector", "rank",
                    "y", "x", "source_y", "source_x", "prominence", "sigma", "log_response"]


def candidate_records(path, metadata, result, role):
    roi = json.loads(metadata["roi"])
    x_offset, y_offset = roi[:2] if roi is not None else (0, 0)
    for detector in ("peaks", "blobs"):
        for rank, candidate in enumerate(result["diagnostics"][detector], start=1):
            y, x = candidate[:2]
            yield {"source_folder": str(path.parent), "filename": path.name, "configuration_role": role,
                   "roi": metadata["roi"], "detector": detector, "rank": rank, "y": y, "x": x,
                   "source_y": y+y_offset, "source_x": x+x_offset,
                   "prominence": candidate[2] if detector == "peaks" else "",
                   "sigma": candidate[2] if detector == "blobs" else "",
                   "log_response": candidate[3] if detector == "blobs" else ""}


def error_record(path, roi, config, role, error, elapsed):
    return {"source_folder": str(path.parent), "filename": path.name, "roi": json.dumps(roi),
            "configuration_role": role, **asdict(config), "inspection_version": INSPECTION_VERSION,
            "config_json": json.dumps(asdict(config), sort_keys=True), "processing_seconds": elapsed,
            "error": f"{type(error).__name__}: {error}"}


def run_image(path, roi, config, role="baseline"):
    start = perf_counter()
    metadata = {"roi": json.dumps(roi)}
    try:
        pixels, metadata = load_region_pixels(path, roi)
        result = analyze_pixels(pixels, config)
        record = measurement_record(path, metadata, result, role)
    except (OSError, ValueError, TypeError, OverflowError, EOFError) as error:
        result = None
        record = {**metadata, **error_record(path, roi, config, role, error, perf_counter()-start)}
    return {"path": path, "metadata": metadata, "result": result, "record": record}


def sensitivity_settings(config):
    trials = [("baseline", config)]
    trials += [(f"sigma_{s}", replace(config, gaussian_sigma=s)) for s in (0, 1, 2)]
    trials += [(f"prominence_{p:g}", replace(config, min_peak_prominence=p)) for p in (0.025, 0.1)]
    trials += [(f"distance_{d}", replace(config, min_peak_distance=d)) for d in (2, 8)]
    trials += [("blobs_off", replace(config, enable_blob_detection=False)),
               ("blobs_on", replace(config, enable_blob_detection=True)),
               ("log_1_3", replace(config, enable_blob_detection=True, blob_min_sigma=1, blob_max_sigma=3)),
               ("log_3_8", replace(config, enable_blob_detection=True, blob_min_sigma=3, blob_max_sigma=8))]
    seen, unique = set(), []
    for name, trial in trials:
        trial.validate()
        # Numeric-equivalent values (e.g. sigma=1 and 1.0) are one trial.
        key = tuple(asdict(trial).items())
        if key not in seen:
            unique.append(("sensitivity_" + name, trial))
            seen.add(key)
    return unique


def sensitivity_roi(row, key, size):
    height, width = row["result"]["pixels"].shape
    w, h = min(size, width), min(size, height)
    x, y = ((width-w)//2, (height-h)//2) if key != "slsfull" else (0, height-h)
    base = json.loads(row["metadata"]["roi"])
    if base is not None:
        x, y = x+base[0], y+base[1]
    return (x, y, w, h)


def save_folder_report(label, rows, notice, output, max_markers):
    plt = get_pyplot()
    fig, axes = plt.subplots(max(1, len(rows)), 5, squeeze=False, figsize=(21, 1.3+4*max(1, len(rows))), layout="constrained")
    try:
        fig.suptitle(f"{label} — candidate image features, NOT verified ion counts\n"
                     f"Cyan +: peaks on smoothed copy. Orange circle: LoG on original, radius √2 sigma. Strongest {max_markers} per detector shown.\n"
                     "Full counts in summaries and CSV. Background from unsmoothed ROI. uint8 /255; no automatic resize or ROI.", fontsize=11)
        if not rows:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0, 0.5, textwrap.fill(notice or "No images requested", 40))
        for row_axes, row in zip(axes, rows):
            result, record = row["result"], row["record"]
            if result is None:
                for axis in row_axes:
                    axis.set_axis_off()
                row_axes[0].text(0, 1, textwrap.fill(f'{row["path"].name}: {record["error"]}', 40), va="top", fontsize=8)
                continue
            draw_grayscale(row_axes[0], result["pixels"], "Original ROI")
            row_axes[0].set_xlabel(textwrap.fill(row["path"].name, 36) + f'\n{record["width"]} × {record["height"]}; ROI={record["roi"]}', fontsize=7)
            draw_grayscale(row_axes[1], result["working"], "Smoothed for peaks")
            draw_detector(row_axes[2], result, "peaks", max_markers)
            draw_detector(row_axes[3], result, "blobs", max_markers)
            row_axes[4].set_axis_off()
            row_axes[4].text(0, 1, summary_text(record), va="top", fontsize=9)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def save_sensitivity_report(label, rows, output, max_markers):
    plt = get_pyplot()
    columns = 5
    count = max(1, len(rows))
    fig, axes = plt.subplots((count+columns-1)//columns, columns, squeeze=False,
                             figsize=(20, 1.5+4.5*((count+columns-1)//columns)), layout="constrained")
    try:
        first = rows[0] if rows else None
        detail = f'{first["path"].name}; ROI={first["metadata"]["roi"]}' if first else "No successful source image"
        fig.suptitle(f"{label} sensitivity — {detail}\n"
                     "Cyan + peaks; orange circles LoG (r=√2 sigma). Strongest markers only; counts complete.\n"
                     "One setting varied at a time; background re-estimated on this crop. No class labels.", fontsize=10)
        for axis in axes.flat:
            axis.set_axis_off()
        for axis, row in zip(axes.flat, rows):
            result, record = row["result"], row["record"]
            if result is None:
                axis.text(0, 0.9, textwrap.fill(record["error"], 35), va="top", fontsize=8)
                continue
            axis.set_axis_on()
            draw_grayscale(axis, result["pixels"], "")
            for detector in ("peaks", "blobs"):
                draw_candidates(axis, result, detector, max_markers, numbered=False)
            axis.set_title(record["configuration_role"].removeprefix("sensitivity_") +
                           f'\ns={record["gaussian_sigma"]:g}, d={record["min_peak_distance"]}, p={record["min_peak_prominence"]:g}; '
                           f'LoG={record["enable_blob_detection"]} [{record["blob_min_sigma"]:g},{record["blob_max_sigma"]:g}]\n'
                           f'window={record["median_window"]}, LoG cutoff={record["log_response_threshold"]:g}\n'
                           f'peaks={record["peak_count"]}, blobs={record["blob_count"]}; {record["processing_seconds"]:.2f}s', fontsize=9)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-size", type=positive_int, default=384)
    for key, label, count in GROUPS:
        parser.add_argument(f"--{key}-dir", type=Path, default=Path("data/raw") / label)
        parser.add_argument(f"--{key}-count", type=nonnegative_count, default=count)
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        trials = sensitivity_settings(config) if not args.skip_sensitivity else []
        groups = [(key, label, *select_images(getattr(args, key+"_dir"), getattr(args, key+"_count"))) for key, label, _ in GROUPS]
        outputs = [OUTPUT_DIRECTORY/f"{key}_spot_report.png" for key, _, _, _ in groups]
        outputs += [OUTPUT_DIRECTORY/f"{key}_spot_sensitivity.png" for key, _, _, _ in groups] if trials else []
        outputs += [OUTPUT_DIRECTORY/"spot_summary.csv", OUTPUT_DIRECTORY/"spot_candidates.csv"]
        originals = {p.resolve() for _, _, paths, _ in groups for p in paths}
        if any(p.resolve() in originals for p in outputs):
            raise ValueError("An output matches a selected source image; choose a different input folder")
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        errors, total = 0, 0
        with outputs[-2].open("w", newline="", encoding="utf-8") as summary_file, outputs[-1].open("w", newline="", encoding="utf-8") as candidate_file:
            summary_writer = csv.DictWriter(summary_file, fieldnames=CSV_FIELDS)
            candidate_writer = csv.DictWriter(candidate_file, fieldnames=CANDIDATE_FIELDS)
            summary_writer.writeheader()
            candidate_writer.writeheader()

            def record_row(row):
                summary_writer.writerow(row["record"])
                if row["result"] is not None:
                    candidate_writer.writerows(candidate_records(row["path"], row["metadata"], row["result"], row["record"]["configuration_role"]))
                summary_file.flush()
                candidate_file.flush()

            for key, label, paths, notice in groups:
                print(f"{label}: {len(paths)} selected. {notice}", flush=True)
                rows = []
                for path in paths:
                    print(f"  Analysing {path.name} ...", flush=True)
                    row = run_image(path, args.roi, config)
                    record_row(row)
                    rows.append(row)
                    total += 1
                    errors += bool(row["record"]["error"])
                    record = row["record"]
                    print("  " + (record["error"] or f'peaks={record["peak_count"]}, blobs={record["blob_count"]}, {record["processing_seconds"]:.3f}s'), flush=True)
                save_folder_report(label, rows, notice, OUTPUT_DIRECTORY/f"{key}_spot_report.png", args.max_markers)
                if trials:
                    successful = [row for row in rows if row["result"] is not None]
                    trial_rows = []
                    if successful:
                        source = successful[min(1, len(successful)-1)] if key == "coloured" else successful[0]
                        roi = sensitivity_roi(source, key, args.sensitivity_size)
                        for role, trial in trials:
                            print(f"  {role}: {source['path'].name}, ROI={roi}", flush=True)
                            row = run_image(source["path"], roi, trial, role)
                            record_row(row)
                            trial_rows.append(row)
                            total += 1
                            errors += bool(row["record"]["error"])
                    save_sensitivity_report(label, trial_rows, OUTPUT_DIRECTORY/f"{key}_spot_sensitivity.png", args.max_markers)
        print(f"Saved {total} image/configuration rows ({errors} errors): {outputs[-2]}")
        print(f"All candidate positions: {outputs[-1]}")
        return 1 if errors else 0
    except (OSError, ValueError, TypeError, ImportError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
