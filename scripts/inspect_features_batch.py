"""Sorted historical-image evidence reports, with small one-setting ROI trials.

Run: python -m scripts.inspect_features_batch
Default selection: Coloured 3, SLSCropped 6, SLSFull 4. Main reports analyse
full images unless --roi is supplied. Sensitivity uses one recorded ROI per
folder: around a central candidate in second Coloured (or first available) and
first cropped; bottom-left first full image. An additional central crop compares
geometry with the scattering-heavy corner. Background is re-estimated per ROI.
No resizing, padding, class labels, training or parameter grids on full images.
Reruns replace derived outputs only, under data/processed/diagnostics/feature_batch.
"""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import textwrap

import numpy as np

from scripts.inspect_background import get_pyplot
from scripts.inspect_background_batch import GROUPS, nonnegative_count, select_images
from scripts.inspect_spots import positive_int, central_candidate
from scripts.inspect_features import (
    INSPECTION_VERSION, add_arguments, config_from_args, load_prepared, analyze_prepared,
    measurement_record, draw_grayscale, draw_regions, draw_spots, evidence_text, format_value,
)
from src.classification_system.feature_extraction.image_features import ImageFeatures


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/feature_batch")
CSV_FIELDS = ["source_folder", "filename", "source_id", "width", "height", "roi",
    "source_dtype", "source_mode", "input_dtype", "intensity_scale", "prepared_dtype",
    "float32_rounding", "prior_resize", "prior_padding", "resize_applied", "padding_applied",
    "preprocessing_version", *ImageFeatures.FEATURE_NAMES, "feature_version", "configuration_role",
    "quality_flags", "config_json", "signal_to_noise_available", "threshold", "processing_seconds",
    "inspection_version", "warnings", "error"]


def run_image(path, roi, config, args, role="baseline"):
    metadata = {"roi": json.dumps(roi)}
    try:
        frame, metadata = load_prepared(path, roi, args.preprocessing_version, args.prior_resize, args.prior_padding)
        result = analyze_prepared(frame, config)
        record = measurement_record(path, metadata, result, role)
    except (OSError, ValueError, TypeError, OverflowError, EOFError) as error:
        result = None
        record = {"source_folder": str(path.parent), "filename": path.name, "source_id": str(path),
                  **metadata, "configuration_role": role, "config_json": json.dumps(asdict(config), sort_keys=True),
                  "inspection_version": INSPECTION_VERSION, "error": f"{type(error).__name__}: {error}"}
    return {"path": path, "metadata": metadata, "result": result, "record": record}


def sensitivity_settings(config):
    """One field at a time; each vector can change in several dimensions."""
    alternatives = [
        ("gaussian_sigma", 0), ("gaussian_sigma", 2),
        ("threshold_k", 2 if config.threshold_k != 2 else 6),
        ("min_region_area", config.min_region_area*4),
        ("min_peak_prominence", 0.1 if config.min_peak_prominence != 0.1 else 0.025),
        ("peak_baseline_window", 13 if config.peak_baseline_window != 13 else 5),
        ("min_peak_distance", 8 if config.min_peak_distance != 8 else 2),
        ("min_log_response", 0.1 if config.min_log_response != 0.1 else 0.025),
        ("enable_blob_detection", not config.enable_blob_detection),
        ("enable_gaussian_fit", not config.enable_gaussian_fit),
    ]
    trials = [("roi_baseline", replace(config))]
    for field, value in alternatives:
        if getattr(config, field) != value:
            trial = replace(config, **{field: value})
            trial.validate()
            trials.append((f"{field}={value}", trial))
    return trials


def selected_roi(row, size, corner=False):
    diag = row["result"]["diagnostics"]
    h, w = diag["original_image"].shape
    width, height = min(w, size), min(h, size)
    x, y = (0, h-height) if corner else ((w-width)//2, (h-height)//2)
    if not corner:
        # Prefer a peak nearest the image centre, then a blob. Ordering only
        # affects this exploratory crop, never analysis counts or detector ranks.
        # The existing helper restricts candidates to the central half of both axes.
        central_order = {kind: sorted(diag["spots"][kind],
                         key=lambda p: (p[0]-h/2)**2+(p[1]-w/2)**2)
                         for kind in ("peaks", "blobs")}
        candidate = central_candidate({"pixels": diag["original_image"], "diagnostics": central_order})
        if candidate is not None:
            cy, cx = candidate[2][:2]
            x = max(0, min(w-width, int(cx)-width//2))
            y = max(0, min(h-height, int(cy)-height//2))
    base = json.loads(row["metadata"]["roi"])
    if base:
        x, y = x+base[0], y+base[1]
    return (x, y, width, height)


def save_folder_report(label, rows, notice, output, max_markers):
    plt = get_pyplot()
    fig, axes = plt.subplots(max(1, len(rows)), 6, squeeze=False,
                             figsize=(27, 1.5+4.5*max(1, len(rows))), layout="constrained")
    try:
        fig.suptitle(f"{label} — descriptive evidence, no verified population labels\n"
                     "Original / regions / peaks / LoG / vector / flags. Full analytical counts; markers limited for display.\n"
                     "uint8 luminance /255; other depths native units. No resize or padding applied here.", fontsize=13)
        if not rows:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0, 0.8, textwrap.fill(notice or "No images requested", 40), va="top")
        for panels, row in zip(axes, rows):
            result, record = row["result"], row["record"]
            if result is None:
                for axis in panels:
                    axis.set_axis_off()
                panels[0].text(0, 1, textwrap.fill(f'{row["path"].name}: {record["error"]}', 45), va="top", fontsize=9)
                continue
            draw_grayscale(panels[0], result["diagnostics"]["original_image"], "Original grayscale input")
            panels[0].set_xlabel(textwrap.fill(row["path"].name, 34) + f'\n{record["width"]} × {record["height"]}; ROI={record["roi"]}', fontsize=8)
            draw_regions(panels[1], result)
            draw_spots(panels[2], result, "peaks", max_markers)
            draw_spots(panels[3], result, "blobs", max_markers)
            for panel in panels[4:]:
                panel.set_axis_off()
            panels[4].text(0, 1, evidence_text(record), va="top", fontsize=9)
            panels[4].set_title("13 float32 evidence values", fontsize=11)
            flags = json.loads(record["quality_flags"])
            text = ("\n".join(textwrap.fill(f, 36) for f in flags) or "No extraction flags")
            text += f'\n\nSNR available: {record["signal_to_noise_available"]}\nTime: {record["processing_seconds"]:.3f}s\n'
            text += textwrap.fill("Global SNR follows the brightest pixel. Zero detections do not establish absence. Unavailable fit = NaN.", 37)
            panels[5].text(0, 1, text, va="top", fontsize=10)
            panels[5].set_title("Quality flags / interpretation", fontsize=11)
        fig.savefig(output, dpi=130)
    finally:
        plt.close(fig)


def save_sensitivity_report(label, rows, output):
    """Full vector table plus a within-ROI delta heatmap, without mixing units."""
    plt = get_pyplot()
    fig, axes = plt.subplots(2, 1, figsize=(23, 13), layout="constrained")
    try:
        names = ImageFeatures.FEATURE_NAMES
        successful = [r for r in rows if r["result"] is not None]
        for axis in axes:
            axis.set_axis_off()
        fig.suptitle(f"{label} — complete-vector sensitivity on a small recorded ROI\n"
                     "One setting changes per trial; background is re-estimated after cropping. No population labels.", fontsize=13)
        if not successful:
            axes[0].text(0, 0.5, "No successful ROI trials")
        else:
            labels = [r["record"]["configuration_role"] for r in successful]
            values = np.stack([r["result"]["vector"] for r in successful]).astype(np.float64)
            cells = [[label]+[format_value(v) for v in vector] for label, vector in zip(labels, values)]
            table = axes[0].table(cellText=cells, colLabels=["Setting"]+[n.replace("_", "\n") for n in names],
                                  colWidths=[0.18]+[0.82/13]*13, bbox=[0, 0, 1, 0.92])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for column in range(14):
                cell = table[0, column]
                cell.set_height(cell.get_height()*1.8)
            first = successful[0]
            axes[0].set_title(f'{first["path"].name}; baseline ROI={first["metadata"]["roi"]}\n'
                              'Exact ROIs, flags and settings in feature_sensitivity.csv; unavailable = NaN', fontsize=10)
            # A column-relative display scale avoids comparing area and intensity units.
            delta = values-values[0]
            scale = np.max(np.where(np.isfinite(delta), np.abs(delta), 0), axis=0)
            scale[scale == 0] = 1
            axes[1].set_axis_on()
            cmap = plt.get_cmap("coolwarm").with_extremes(bad="#bdbdbd")
            axes[1].imshow(np.ma.masked_invalid(delta/scale), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            axes[1].set_xticks(range(13), [n.replace("_", "\n") for n in names], fontsize=9)
            axes[1].set_yticks(range(len(labels)), labels, fontsize=9)
            axes[1].set_title("Change from ROI baseline, each column scaled to its largest absolute change\n"
                              "Blue decrease; red increase; white unchanged; grey unavailable comparison. Use table for physical values.", fontsize=11)
        fig.savefig(output, dpi=140)
    finally:
        plt.close(fig)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-size", type=positive_int, default=192)
    for key, label, count in GROUPS:
        parser.add_argument(f"--{key}-dir", type=Path, default=Path("data/raw")/label)
        parser.add_argument(f"--{key}-count", type=nonnegative_count, default=count)
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        trials = [] if args.skip_sensitivity else sensitivity_settings(config)
        groups = [(key, label, *select_images(getattr(args, key+"_dir"), getattr(args, key+"_count"))) for key, label, _ in GROUPS]
        outputs = [OUTPUT_DIRECTORY/f"{key}_feature_{suffix}.png" for key, _, _, _ in groups
                   for suffix in (("report", "sensitivity") if trials else ("report",))]
        outputs += [OUTPUT_DIRECTORY/name for name in ("feature_summary.csv", "feature_sensitivity.csv", "feature_vectors.npy", "feature_schema.json")]
        originals = {p.resolve() for _, _, paths, _ in groups for p in paths}
        if any(p.resolve() in originals for p in outputs):
            raise ValueError("An output matches a selected source image; choose another input folder")
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        records, sensitivity_records, vectors, vector_rows = [], [], [], []
        errors = 0
        for key, label, paths, notice in groups:
            print(f"{label}: {len(paths)} selected. {notice}", flush=True)
            rows = []
            for path in paths:
                print(f"  Analysing {path.name}", flush=True)
                row = run_image(path, args.roi, config, args)
                rows.append(row)
                records.append(row["record"])
                errors += bool(row["record"]["error"])
                if row["result"] is not None:
                    vectors.append(row["result"]["vector"])
                    vector_rows.append({"source_id": str(path), "summary_row": len(records)-1})
                print("  " + (row["record"]["error"] or f'{row["record"]["processing_seconds"]:.3f}s'), flush=True)
            save_folder_report(label, rows, notice, OUTPUT_DIRECTORY/f"{key}_feature_report.png", args.max_markers)
            if trials:
                successful = [r for r in rows if r["result"] is not None]
                trial_rows = []
                if successful:
                    source = successful[min(1, len(successful)-1)] if key == "coloured" else successful[0]
                    roi = selected_roi(source, args.sensitivity_size, corner=key == "slsfull")
                    jobs = [(role, trial, roi) for role, trial in trials]
                    if key == "slsfull":
                        jobs.append(("central_roi_same_config", config, selected_roi(source, args.sensitivity_size)))
                    for role, trial, crop in jobs:
                        print(f"  {role}; ROI={crop}", flush=True)
                        row = run_image(source["path"], crop, trial, args, role)
                        trial_rows.append(row)
                        sensitivity_records.append(row["record"])
                        errors += bool(row["record"]["error"])
                save_sensitivity_report(label, trial_rows, OUTPUT_DIRECTORY/f"{key}_feature_sensitivity.png")
                # Release full-resolution arrays before proceeding to another folder.
                trial_rows.clear()
            rows.clear()
        write_csv(OUTPUT_DIRECTORY/"feature_summary.csv", records)
        write_csv(OUTPUT_DIRECTORY/"feature_sensitivity.csv", sensitivity_records)
        matrix = np.stack(vectors) if vectors else np.empty((0, 13), dtype=np.float32)
        np.save(OUTPUT_DIRECTORY/"feature_vectors.npy", matrix, allow_pickle=False)
        schema = {"feature_names": list(ImageFeatures.FEATURE_NAMES), "dtype": "float32", "shape": list(matrix.shape),
                  "missing": "NaN for unavailable optional features; unavailable SNR is zero plus flag/availability column",
                  "disabled_blobs": "zero count/sigma; consult config_json to distinguish disabled from no detections",
                  "rows": vector_rows, "configuration": asdict(config), "inspection_version": INSPECTION_VERSION,
                  "labels": "none; descriptive evidence only"}
        (OUTPUT_DIRECTORY/"feature_schema.json").write_text(json.dumps(schema, indent=2)+"\n", encoding="utf-8")
        print(f"Saved {len(records)} image rows and {len(sensitivity_records)} ROI trials; {errors} errors. {OUTPUT_DIRECTORY}")
        return 1 if errors else 0
    except (OSError, ValueError, TypeError, ImportError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
