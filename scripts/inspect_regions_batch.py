"""Compare candidate bright regions in sorted historical screenshots.

Run from the repository root: python -m scripts.inspect_regions_batch
Defaults: 3 Coloured, 6 SLSCropped, 4 SLSFull files. No automatic ROI is used.
The baseline uses feature configuration settings; k=2/4/6 are also compared.
For the first successfully analysed image per folder, compare sigma=0 with
configured sigma (or 1 if configured sigma=0). Duplicate settings run once.
Background always comes from the unsmoothed ROI, including smoothing trials.
These are candidate regions, not ion counts or classification predictions.
Reruns replace only derived reports in data/processed/diagnostics/region_batch.
"""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import textwrap

from scripts.inspect_background import get_pyplot
from scripts.inspect_background_batch import GROUPS, nonnegative_count, select_images
from scripts.inspect_regions import (
    INSPECTION_VERSION, SIGNAL_DEFINITION, add_analysis_arguments, analyze_pixels,
    config_from_args, draw_grayscale, draw_overlay, load_region_pixels,
    measurement_record, summary_text,
)


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/region_batch")
CSV_FIELDS = [
    "source_folder", "filename", "width", "height", "roi", "source_dtype", "source_mode",
    "input_dtype", "intensity_scale", "analysis_dtype", "configuration_role",
    "gaussian_sigma", "gaussian_mode", "gaussian_truncate", "background_median",
    "scaled_mad_noise", "background_source", "threshold_k", "threshold", "min_region_area",
    "initial_region_count", "accepted_region_count", "rejected_region_count",
    "largest_region_area", "total_bright_area", "total_signal", "candidate_pixels_pct",
    "accepted_pixels_pct", "connectivity", "threshold_comparison", "area_comparison",
    "signal_definition", "feature_version", "inspection_version", "config_json", "warnings", "error",
]


def analysis_settings(config, ks, include_smoothing):
    """Deduplicate equivalent trials while recording why each was requested."""
    trials = [(config, "baseline")]
    trials += [(replace(config, threshold_k=k), "threshold") for k in ks]
    if include_smoothing:
        trials += [(replace(config, gaussian_sigma=0), "smoothing_off"),
                   (replace(config, gaussian_sigma=config.gaussian_sigma or 1), "smoothing_on")]
    unique = {}
    for settings, role in trials:
        settings.validate()
        key = (settings.threshold_k, settings.gaussian_sigma, settings.min_region_area)
        if key not in unique:
            unique[key] = (settings, [])
        unique[key][1].append(role)
    return list(unique.values())


def analyse_image(path, roi, config, ks, include_smoothing):
    settings = analysis_settings(config, ks, include_smoothing)
    metadata = {"roi": json.dumps(roi)}
    pixels, load_error = None, None
    try:
        pixels, metadata = load_region_pixels(path, roi)
    except (OSError, ValueError, TypeError, OverflowError, EOFError) as error:
        load_error = error
    records, baseline, smoothing = [], None, {}
    for trial, roles in settings:
        try:
            if load_error is not None:
                raise load_error
            result = analyze_pixels(pixels, trial)
            record = measurement_record(path, metadata, result)
            if "baseline" in roles:
                baseline = result
            for role in ("smoothing_off", "smoothing_on"):
                if role in roles:
                    smoothing[role] = result
        except (OSError, ValueError, TypeError, OverflowError) as error:
            record = {
                "source_folder": str(path.parent), "filename": path.name, **metadata,
                "gaussian_sigma": trial.gaussian_sigma, "threshold_k": trial.threshold_k,
                "min_region_area": trial.min_region_area, "feature_version": trial.feature_version,
                "inspection_version": INSPECTION_VERSION, "signal_definition": SIGNAL_DEFINITION,
                "config_json": json.dumps(asdict(trial), sort_keys=True),
                "error": f"{type(error).__name__}: {error}",
            }
        record["configuration_role"] = "|".join(roles)
        records.append(record)
    return {"path": path, "metadata": metadata, "baseline": baseline,
            "records": records, "smoothing": smoothing}


def sensitivity_text(records):
    lines = ["k    accepted   area(px)   mask(%)"]
    for record in records:
        if "threshold" not in record["configuration_role"].split("|"):
            continue
        if record["error"]:
            lines.append(f'{record["threshold_k"]:g}    ERROR')
        else:
            lines.append(f'{record["threshold_k"]:<4g} {record["accepted_region_count"]:<10} '
                         f'{record["total_bright_area"]:<10} {record["accepted_pixels_pct"]:.3f}')
    return "\n".join(lines)


def save_folder_report(label, rows, notice, output):
    plt = get_pyplot()
    fig, axes = plt.subplots(max(1, len(rows)), 4, squeeze=False, figsize=(18, 1.4 + 4.8 * max(1, len(rows))),
                             gridspec_kw={"width_ratios": [3, 3, 3, 3.2]}, layout="constrained")
    try:
        fig.suptitle(f"{label} — CANDIDATE BRIGHT REGIONS, not confirmed ions\n"
                     "Background: unsmoothed ROI median/MAD. Masks: working image > threshold; 8-connectivity; area >= minimum.\n"
                     "uint8 /255; other depths retain units. No automatic ROI/resize. Cyan outlines; yellow IDs on largest 12.\n"
                     "Signal uses working pixels above background. Displayed intensities are not calibrated fluorescence."
                     + (f"\n{notice}" if notice else ""), fontsize=10)
        if not rows:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0, 0.5, textwrap.fill(notice or "No images requested", 45))
        for row_axes, row in zip(axes, rows):
            record = next(r for r in row["records"] if "baseline" in r["configuration_role"].split("|"))
            result = row["baseline"]
            if result is None:
                for axis in row_axes:
                    axis.set_axis_off()
                row_axes[0].text(0, 0.95, textwrap.fill(f'{row["path"].name}: {record["error"]}', 40), va="top")
                continue
            draw_grayscale(row_axes[0], result["pixels"], "Unsmoothed grayscale ROI")
            row_axes[0].set_xlabel(textwrap.fill(row["path"].name, 42) + f'\n{record["width"]} × {record["height"]} px; ROI={record["roi"]}', fontsize=8)
            row_axes[1].imshow(result["diagnostics"]["candidate_mask"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            row_axes[1].set_title("Threshold mask before filtering", fontsize=10)
            row_axes[1].tick_params(labelsize=8)
            draw_overlay(row_axes[2], result)
            row_axes[3].set_axis_off()
            row_axes[3].text(0, 1, summary_text(record) + "\n\nSensitivity (same sigma/area):\n" + sensitivity_text(row["records"]),
                            va="top", fontsize=8.5, family="monospace")
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def save_smoothing_report(examples, output):
    plt = get_pyplot()
    fig, axes = plt.subplots(max(1, len(examples)), 4, squeeze=False, figsize=(18, 1.2 + 4.8 * max(1, len(examples))), layout="constrained")
    try:
        fig.suptitle("Smoothing comparison — first successful image per folder; candidate regions, not ion counts\n"
                     "Same unsmoothed background, k and minimum area. Cyan outlines; up to 12 largest region IDs.\n"
                     "Reflect boundaries; Gaussian truncate=4. Signal uses each working image.", fontsize=11)
        if not examples:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0, 0.5, "No successful smoothing comparisons")
        for row_axes, (label, row) in zip(axes, examples):
            draw_grayscale(row_axes[0], row["baseline"]["pixels"], label + " unsmoothed input")
            row_axes[0].set_xlabel(textwrap.fill(row["path"].name, 42), fontsize=8)
            summaries = []
            for axis, role in zip(row_axes[1:3], ("smoothing_off", "smoothing_on")):
                result = row["smoothing"][role]
                record = measurement_record(row["path"], row["metadata"], result)
                draw_overlay(axis, result, f'Sigma={record["gaussian_sigma"]:g} px')
                summaries.append(summary_text(record))
            row_axes[3].set_axis_off()
            row_axes[3].text(0, 1, "OFF\n" + summaries[0] + "\n\nON\n" + summaries[1], va="top", fontsize=8)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_analysis_arguments(parser)
    parser.add_argument("--sensitivity-ks", type=float, nargs="+", default=[2, 4, 6])
    for key, label, count in GROUPS:
        parser.add_argument(f"--{key}-dir", type=Path, default=Path("data/raw") / label)
        parser.add_argument(f"--{key}-count", type=nonnegative_count, default=count)
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        analysis_settings(config, args.sensitivity_ks, True)  # Validate before saving anything.
        selections = [(key, label, *select_images(getattr(args, key + "_dir"), getattr(args, key + "_count"))) for key, label, _ in GROUPS]
        outputs = [OUTPUT_DIRECTORY / f"{key}_region_report.png" for key, _, _, _ in selections]
        outputs += [OUTPUT_DIRECTORY / "region_smoothing_comparison.png", OUTPUT_DIRECTORY / "region_summary.csv"]
        originals = {path.resolve() for _, _, paths, _ in selections for path in paths}
        if any(output.resolve() in originals for output in outputs):
            raise ValueError("An output path matches a selected input image; choose a different input folder")
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        all_records, examples = [], []
        for key, label, paths, notice in selections:
            rows, representative_found = [], False
            for path in paths:
                row = analyse_image(path, args.roi, config, args.sensitivity_ks, not representative_found)
                rows.append(row)
                all_records.extend(row["records"])
                if row["baseline"] is not None and len(row["smoothing"]) == 2:
                    examples.append((label, row))
                    representative_found = True
            output = OUTPUT_DIRECTORY / f"{key}_region_report.png"
            save_folder_report(label, rows, notice, output)
            print(f"{label}: {len(rows)} selected; {notice or 'requested sample available'}")
            for row in rows:
                baseline = row["records"][0]
                detail = baseline["error"] or (f'initial={baseline["initial_region_count"]}, accepted={baseline["accepted_region_count"]}, '
                                              f'rejected={baseline["rejected_region_count"]}, area={baseline["total_bright_area"]} px, '
                                              f'threshold={baseline["threshold"]:.5g}')
                print(f'  {row["path"].name}: {detail}')
            print(f"  Report: {output}")
        save_smoothing_report(examples, outputs[-2])
        with outputs[-1].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(all_records)
        failures = sum(bool(record["error"]) for record in all_records)
        print(f"Saved {len(all_records)} image/configuration rows ({failures} errors): {outputs[-1]}")
        print(f"Smoothing comparison: {outputs[-2]}")
        return 1 if failures else 0
    except (OSError, ValueError, TypeError, ImportError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
