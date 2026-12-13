"""Inspect the complete evidence vector; never assign ion-population labels.

Run from the project root: python -m scripts.inspect_features --image PATH
The shared loader uses FileImageSource and IntensityProcessor: RGB luminance
0.299 R + 0.587 G + 0.114 B (alpha ignored), uint8 black=0 /255 clipped to [0,1].
Other image depths keep native units. 2D .npy arrays are never normalised again.
An explicit ROI is cropped; no resize or padding is applied. All inputs are
converted to float32 for PreparedImage, with range/finite checks before casting.
Prior resizing/padding and the original .npy preprocessing version cannot be
inferred from pixels; supply provenance flags when known.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import textwrap
from time import perf_counter

import numpy as np

from scripts.inspect_background import get_pyplot
from scripts.inspect_regions import draw_grayscale, draw_overlay, load_region_pixels
from scripts.inspect_spots import add_arguments as add_spot_arguments
from scripts.inspect_spots import config_from_args as spot_config_from_args, draw_detector
from src.preprocessing.prepared_image import PreparedImage
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.classification_system.feature_extraction.image_features import ImageFeatures


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/features")
INSPECTION_VERSION = "features-v1"


def add_arguments(parser):
    add_spot_arguments(parser)
    parser.add_argument("--min-region-area", type=int)
    parser.add_argument("--preprocessing-version", help="Known source preprocessing version, especially for .npy")
    parser.add_argument("--prior-resize", choices=("unknown", "yes", "no"), default="unknown")
    parser.add_argument("--prior-padding", choices=("unknown", "yes", "no"), default="unknown")


def config_from_args(args):
    config = spot_config_from_args(args)
    if args.min_region_area is not None:
        config.min_region_area = args.min_region_area
    config.validate()
    return config


def load_prepared(path, roi=None, preprocessing_version=None, prior_resize="unknown", prior_padding="unknown"):
    pixels, metadata = load_region_pixels(path, roi)
    if not (np.issubdtype(pixels.dtype, np.integer) or np.issubdtype(pixels.dtype, np.floating)):
        raise TypeError("Input must contain real numeric pixels (not boolean or complex)")
    if pixels.size == 0 or not np.isfinite(pixels).all():
        raise ValueError("Input must be nonempty and contain only finite pixels")
    limit = float(np.finfo(np.float32).max)
    if float(pixels.min()) < -limit or float(pixels.max()) > limit:
        raise ValueError("Input pixels exceed the float32 range required by PreparedImage")
    version = preprocessing_version or ("unknown-source-npy" if Path(path).suffix.lower() == ".npy" else "inspection-grayscale-v1")
    converted = pixels.astype(np.float32, copy=True)
    metadata.update(preprocessing_version=version, prepared_dtype="float32",
                    float32_rounding=not np.array_equal(converted, pixels),
                    prior_resize=prior_resize, prior_padding=prior_padding,
                    resize_applied=False, padding_applied=False)
    frame = PreparedImage(converted, str(path), tuple(roi) if roi is not None else None, version)
    return frame, metadata


def analyze_prepared(frame, config):
    start = perf_counter()
    features, diagnostics = ImageFeatureExtractor(config).extract_with_diagnostics(frame)
    # Check the actual future model contract, including float32 representability.
    vector = features.to_vector()
    return {"features": features, "diagnostics": diagnostics, "vector": vector,
            "processing_seconds": perf_counter()-start}


def measurement_record(path, metadata, result, role="baseline"):
    features, diag = result["features"], result["diagnostics"]
    config = asdict(diag["config"])
    warnings = ["Descriptive screenshot evidence; no verified population labels",
                "Global SNR uses the brightest original pixel, including scattering/hot pixels",
                "No resize/padding applied here; prior geometry is recorded separately"]
    if metadata["float32_rounding"]:
        warnings.append("Input rounded to float32 for PreparedImage")
    if diag["config"].enable_gaussian_fit:
        warnings.append("Fit targets strongest global peak; convergence does not establish a physical single source")
        if not diag["spots"]["gaussian_fit_success"]:
            warnings.append("Gaussian fit requested but unavailable")
    if metadata["prior_padding"] != "no":
        warnings.append("Prior padding unknown/present: may bias background median and MAD")
    values = dict(zip(ImageFeatures.FEATURE_NAMES, result["vector"].tolist()))
    return {"source_folder": str(Path(path).parent), "filename": Path(path).name,
            "source_id": features.source_id, **metadata, **values,
            "feature_version": features.feature_version, "configuration_role": role,
            "quality_flags": json.dumps(features.quality_flags), "config_json": json.dumps(config, sort_keys=True),
            "signal_to_noise_available": diag["signal_to_noise_available"],
            "threshold": diag["regions"]["threshold"],
            "processing_seconds": result["processing_seconds"], "inspection_version": INSPECTION_VERSION,
            "warnings": "; ".join(warnings), "error": ""}


def format_value(value):
    return "unavailable" if value is None or not np.isfinite(value) else f"{value:.6g}"


def evidence_text(record):
    return "\n".join(f"{name}: {format_value(record.get(name))}" for name in ImageFeatures.FEATURE_NAMES)


def draw_regions(axis, result):
    diag = result["diagnostics"]
    draw_overlay(axis, {"pixels": diag["original_image"], "diagnostics": diag["regions"]})


def draw_spots(axis, result, detector, max_markers):
    diag = result["diagnostics"]
    draw_detector(axis, {"pixels": diag["original_image"], "diagnostics": diag["spots"]}, detector, max_markers)


def details_text(record):
    config = json.loads(record["config_json"])
    return (f'Flags: {record["quality_flags"]}\nSNR available: {record["signal_to_noise_available"]}\n'
            f'ROI: {record["roi"]}; {record["width"]} × {record["height"]}\n'
            f'Prior resize/padding: {record["prior_resize"]}/{record["prior_padding"]}\n'
            f'Preprocessing: {record["preprocessing_version"]}\n{record["intensity_scale"]}\n\n' +
            "\n".join(f"{k}: {v}" for k, v in config.items()) + "\n\n" + textwrap.fill(record["warnings"], 67))


def save_report(path, metadata, result, output, max_markers=40, show=False):
    record = measurement_record(path, metadata, result)
    diag = result["diagnostics"]
    plt = get_pyplot(show)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12), layout="constrained")
    try:
        draw_grayscale(axes[0, 0], diag["original_image"], "Original grayscale ROI")
        draw_grayscale(axes[0, 1], diag["smoothed_image"], "Gaussian-smoothed working image")
        axes[0, 2].imshow(diag["regions"]["candidate_mask"], cmap="gray", vmin=0, vmax=1)
        axes[0, 2].set_title(f'Threshold mask before area filtering\npixel > {record["threshold"]:.6g}')
        draw_regions(axes[0, 3], result)
        draw_spots(axes[1, 0], result, "peaks", max_markers)
        draw_spots(axes[1, 1], result, "blobs", max_markers)
        axes[1, 2].set_axis_off()
        table = axes[1, 2].table(cellText=[[n, format_value(record[n])] for n in ImageFeatures.FEATURE_NAMES],
                               colLabels=["Feature (vector order)", "float32 value"], loc="center", colWidths=[0.7, 0.3])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.65)
        axes[1, 2].set_title("13-element evidence vector; unavailable = NaN")
        axes[1, 3].set_axis_off()
        axes[1, 3].text(0, 1, details_text(record), va="top", fontsize=8)
        fig.suptitle(f"{Path(path).name} — descriptive evidence, no experimental labels\n"
                     "Background / LoG / fit: original. Regions / peaks: smoothed. No resizing or padding applied.")
        fig.savefig(output, dpi=130)
        if show:
            plt.show()
    finally:
        plt.close(fig)


def save_json(output, record, result):
    # Strict JSON uses null for unavailable measurements; the .npy/CSV schema uses NaN.
    vector = [None if np.isnan(v) else float(v) for v in result["vector"]]
    clean_record = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in record.items()}
    output.write_text(json.dumps({"feature_names": list(ImageFeatures.FEATURE_NAMES), "dtype": "float32",
        "feature_vector": vector, "unavailable_encoding": "null (NaN in NumPy)",
        "config": json.loads(record["config_json"]), "record": clean_record,
        "measurements": result["features"].to_dict()}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        frame, metadata = load_prepared(args.image, args.roi, args.preprocessing_version, args.prior_resize, args.prior_padding)
        result = analyze_prepared(frame, config)
        record = measurement_record(args.image, metadata, result)
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=OUTPUT_DIRECTORY, prefix=args.image.stem+"_features_", suffix=".png", delete=False) as handle:
            output = Path(handle.name)
        save_report(args.image, metadata, result, output, args.max_markers, args.show)
        save_json(output.with_suffix(".json"), record, result)
    except (OSError, ValueError, TypeError, ImportError, OverflowError, EOFError) as error:
        parser.exit(2, f"error: {error}\n")
    print(evidence_text(record))
    print(f'Quality flags: {record["quality_flags"]}; SNR available: {record["signal_to_noise_available"]}')
    print(f"Saved: {output}\nSaved: {output.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
