"""Compare global median/MAD on sorted, unlabelled historical screenshots.

Run from the project root: python -m scripts.inspect_background_batch
Defaults: first 3 Coloured, 6 SLSCropped and 4 SLSFull PNG/JPEG/TIFF files.
Only files directly inside each folder are selected (not nested directories).

Decoded uint8 images use fixed black=0, scale=255. RGB/RGBA uses the existing
0.299 R + 0.587 G + 0.114 B conversion; alpha is ignored. Other numeric image
depths retain native intensity units and are flagged as not on the 8-bit scale.
No per-image maximum scaling, ROI, resizing, padding or smoothing is applied.
The single-image tool's preprocessing config/ROI does not affect this comparison.

Figures use a shared grayscale scale within each intensity-unit group and a
shared absolute-deviation scale across ALL selected images in that group.
The deviation display limit is the largest per-image 99th percentile: brighter
deviations saturate visually, without altering any measurements or masks.
CSV standard deviation is population std (ddof=0). Threshold masks use strict >.
Pass --threshold-ks with no values to omit masks and threshold CSV columns.

These are displayed pixel intensities, not calibrated fluorescence counts.
False colour, gradients, borders and diffuse signals can dominate median/MAD.
Threshold masks are exploratory diagnostics, never ion detections or labels.
Reruns replace derived reports under data/processed/diagnostics/background_batch.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import textwrap

import numpy as np

from scripts.inspect_background import diagnostic_measurements, get_pyplot, prepare_image_pixels
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.preprocessing_config import PreprocessingConfig


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/background_batch")
GROUPS = (("coloured", "Coloured", 3), ("slscropped", "SLSCropped", 6), ("slsfull", "SLSFull", 4))
CSV_FIELDS = [
    "source_folder", "filename", "width", "height", "source_dtype", "source_mode",
    "analysis_dtype", "intensity_scale", "background_median", "raw_mad",
    "scaled_mad_noise", "mean", "std", "warnings", "error",
]


def select_images(folder, count):
    """Return sorted supported files and a nonfatal shortage message."""
    if not folder.is_dir():
        return [], f"Folder missing or not a directory: {folder}; selected 0/{count}"
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FileImageSource.SUPPORTED_FORMATS)
    selected = files[:count]
    notice = f"Only {len(selected)}/{count} requested images available" if len(selected) < count else ""
    return selected, notice


def threshold_fields(ks):
    return [field for k in ks for field in (f"threshold_k_{k:g}", f"above_pct_k_{k:g}")]


def analyse_image(path, config, ks):
    """Keep image-level failures in the CSV and continue with the other files."""
    record = dict.fromkeys(CSV_FIELDS + threshold_fields(ks), "")
    record.update(source_folder=str(path.parent), filename=path.name)
    try:
        frame = FileImageSource().load(path)
        is_8bit = frame.pixels.dtype == np.uint8
        record.update(
            source_dtype=str(frame.pixels.dtype), source_mode=frame.metadata["original_mode"],
            width=frame.pixels.shape[1], height=frame.pixels.shape[0],
        )
        preprocessing = PreprocessingConfig(intensity_mode="fixed" if is_8bit else "none")
        pixels, _ = prepare_image_pixels(frame, preprocessing)
        record["analysis_dtype"] = str(pixels.dtype)
        record["intensity_scale"] = "decoded 8-bit / 255" if is_8bit else "native units (unscaled)"
        stats, _, deviations, _, _ = diagnostic_measurements(pixels, config)
        values = pixels.astype(np.float64)
        record.update(background_median=stats.level, raw_mad=float(np.median(deviations)),
                      scaled_mad_noise=stats.noise, mean=float(values.mean()), std=float(values.std()))
        warnings = ["Displayed intensities only; not calibrated fluorescence"]
        if not is_8bit:
            warnings.append("Native units are not comparable to the 8-bit /255 scale")
        if frame.pixels.ndim == 3 and frame.pixels.shape[2] == 4 and np.any(frame.pixels[..., 3] != 255):
            warnings.append("Nonopaque alpha ignored by grayscale conversion")
        if record["raw_mad"] == 0:
            warnings.append("MAD is zero despite variation" if np.ptp(values) > 0 else "Uniform image; MAD is zero")
        record["warnings"] = "; ".join(warnings)
        for k in ks:
            threshold = stats.level + k * stats.noise
            if not np.isfinite(threshold):
                raise ValueError(f"Non-finite diagnostic threshold at k={k:g}")
            record[f"threshold_k_{k:g}"] = threshold
            record[f"above_pct_k_{k:g}"] = 100 * float(np.count_nonzero(values > threshold)) / values.size
        return {"record": record, "pixels": pixels, "display_p99": float(np.percentile(deviations, 99))}
    except (OSError, ValueError, TypeError, OverflowError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        return {"record": record, "pixels": None}


def display_scales(rows):
    """Shared limits across folders; only display contrast is affected."""
    scales = {}
    for row in rows:
        if row["pixels"] is None:
            continue
        key = row["record"]["intensity_scale"]
        low, high = (0.0, 1.0) if key == "decoded 8-bit / 255" else (float(row["pixels"].min()), float(row["pixels"].max()))
        old = scales.get(key, (low, high, 0.0))
        scales[key] = (min(low, old[0]), max(high, old[1]), max(row["display_p99"], old[2]))
    # Nonzero display intervals also handle uniform/zero-MAD images.
    return {key: (low, high if high > low else low + 1, deviation if deviation > 0 else 1)
            for key, (low, high, deviation) in scales.items()}


def save_folder_report(label, rows, notice, scales, ks, output):
    plt = get_pyplot()
    fig, axes = plt.subplots(
        max(1, len(rows)), 3 + len(ks), squeeze=False,
        figsize=(11.5 + 1.8 * len(ks), 1.4 + 3.5 * max(1, len(rows))),
        gridspec_kw={"width_ratios": [3, 3, 2.8] + [1.5] * len(ks)}, layout="constrained",
    )
    try:
        fig.suptitle(
            f"{label} — global background comparison ({len(rows)} selected images)\n"
            "RGB luminance = 0.299 R + 0.587 G + 0.114 B; alpha ignored; decoded uint8 /255. No ROI, resize or smoothing.\n"
            "Displayed intensities only, NOT calibrated fluorescence. Masks are exploratory, NOT ion detections.\n"
            "Deviation colour limits shared across folders (largest per-image 99th percentile); display clipping only."
            + (f"\n{notice}" if notice else ""), fontsize=10,
        )
        if not rows:
            for axis in axes[0]:
                axis.set_axis_off()
            axes[0, 0].text(0, 0.5, notice or "No images requested", wrap=True)
        for index, row in enumerate(rows):
            record, pixels = row["record"], row["pixels"]
            image_axis, deviation_axis, info_axis = axes[index, :3]
            info_axis.set_axis_off()
            if pixels is None:
                for axis in axes[index]:
                    axis.set_axis_off()
                image_axis.text(0, 0.9, textwrap.fill(f'{record["filename"]}\nFAILED: {record["error"]}', 45), va="top", fontsize=10)
                continue
            low, high, deviation_limit = scales[record["intensity_scale"]]
            image_artist = image_axis.imshow(pixels, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            image_axis.set_title("Grayscale analysed pixels", fontsize=11)
            fig.colorbar(image_artist, ax=image_axis, fraction=0.04, pad=0.02, label="Intensity")
            deviations = np.abs(pixels.astype(np.float64) - record["background_median"])
            deviation_artist = deviation_axis.imshow(deviations, cmap="magma", vmin=0, vmax=deviation_limit, interpolation="nearest")
            deviation_axis.set_title("|Pixel − median| (display clipped)", fontsize=11)
            fig.colorbar(deviation_artist, ax=deviation_axis, fraction=0.04, pad=0.02, label="Absolute deviation")
            for axis in (image_axis, deviation_axis):
                axis.set_xlabel("x (columns)", fontsize=9)
                axis.set_ylabel("y (rows)", fontsize=9)
                axis.tick_params(labelsize=8)
            detail = (
                f'{index + 1}. {textwrap.fill(record["filename"], 32)}\n\n'
                f'{record["width"]} × {record["height"]} px (W × H)\n'
                f'{record["source_mode"]} {record["source_dtype"]} → {record["analysis_dtype"]}\n'
                f'{record["intensity_scale"]}\n\n'
                f'Median:  {record["background_median"]:.6g}\n'
                f'Raw MAD:  {record["raw_mad"]:.6g}\n'
                f'1.4826 × MAD:  {record["scaled_mad_noise"]:.6g}\n'
                f'Mean:  {record["mean"]:.6g}\n'
                f'Std (population):  {record["std"]:.6g}'
            )
            if record["raw_mad"] == 0:
                detail += "\n\nZERO MAD: not proof of no variation"
            if "Nonopaque" in record["warnings"]:
                detail += "\n\nNonopaque alpha ignored"
            info_axis.text(0, 0.98, detail, va="top", fontsize=10)
            for column, k in enumerate(ks, 3):
                threshold = record[f"threshold_k_{k:g}"]
                percentage = record[f"above_pct_k_{k:g}"]
                axes[index, column].imshow(pixels.astype(np.float64) > threshold, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                axes[index, column].set_title(f"Exploratory k={k:g}\nT={threshold:.4g}\n{percentage:.3f}% above", fontsize=9)
                axes[index, column].set_xticks([])
                axes[index, column].set_yticks([])
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def nonnegative_count(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("image count must be nonnegative")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, label, count in GROUPS:
        parser.add_argument(f"--{key}-dir", type=Path, default=Path("data/raw") / label)
        parser.add_argument(f"--{key}-count", type=nonnegative_count, default=count)
    parser.add_argument("--feature-config", type=Path, default=Path("config/feature_extraction.json"))
    parser.add_argument("--threshold-ks", nargs="*", type=float, default=[2.0, 4.0, 6.0], help="Positive diagnostic multipliers; use no values to omit masks")
    args = parser.parse_args(argv)
    try:
        config = FeatureExtractionConfig.from_json(args.feature_config)
        if len(set(args.threshold_ks)) != len(args.threshold_ks):
            raise ValueError("--threshold-ks must not contain duplicates")
        for k in args.threshold_ks:
            replace(config, threshold_k=k).validate()
        selections = []
        for key, label, _ in GROUPS:
            files, notice = select_images(getattr(args, f"{key}_dir"), getattr(args, f"{key}_count"))
            selections.append((key, label, files, notice))
        outputs = {OUTPUT_DIRECTORY / f"{key}_background_report.png" for key, _, _ in GROUPS}
        outputs.add(OUTPUT_DIRECTORY / "background_summary.csv")
        if {p.resolve() for p in outputs} & {p.resolve() for _, _, files, _ in selections for p in files}:
            raise ValueError("A report output would overwrite a selected input; choose another source folder")
        groups = [(key, label, [analyse_image(path, config, args.threshold_ks) for path in files], notice)
                  for key, label, files, notice in selections]
        rows = [row for _, _, group, _ in groups for row in group]
        scales = display_scales(rows)
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        for key, label, group, notice in groups:
            output = OUTPUT_DIRECTORY / f"{key}_background_report.png"
            save_folder_report(label, group, notice, scales, args.threshold_ks, output)
            print(f"\n{label}: {sum(row['pixels'] is not None for row in group)}/{len(group)} analysed. {notice}")
            for row in group:
                r = row["record"]
                if r["error"]:
                    print(f"  {r['filename']}: FAILED — {r['error']}")
                else:
                    print(f"  {r['filename']}: median={r['background_median']:.6g}, MAD={r['raw_mad']:.6g}, noise={r['scaled_mad_noise']:.6g}")
            print(f"  Report: {output}")
        summary = OUTPUT_DIRECTORY / "background_summary.csv"
        with summary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS + threshold_fields(args.threshold_ks))
            writer.writeheader()
            writer.writerows(row["record"] for row in rows)
        print(f"\nCSV: {summary}\nDisplayed intensities only. Spatial structure can raise MAD; this is not a classification.")
        return 1 if any(row["record"]["error"] for row in rows) else 0
    except (OSError, ValueError, TypeError, ImportError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
