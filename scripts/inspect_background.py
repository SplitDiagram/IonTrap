"""Inspect global median/MAD estimates; this tool does not classify ions.

Run from the repository root with ``python -m scripts.inspect_background PATH``.
8-bit images use config/preprocessing.json (normally black=0, scale=255).
Other image depths retain their intensity units unless --preprocessing-config
is supplied. A 2D .npy array is treated as already preprocessed: no conversion,
normalisation, configured ROI, resizing or padding is applied. --roi can still
crop it explicitly. Images are never resized or padded by this tool.

Median/MAD assumes most pixels represent background. Gradients, large diffuse
signals, display processing and existing zero padding can bias both estimates.
MAD can be zero for nonuniform images. Historical images are not ground truth.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np

from src.classification_system.feature_extraction.background_estimator import BackgroundEstimator
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.intensity_processor import IntensityProcessor
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.roi_extractor import ROIExtractor


OUTPUT_DIRECTORY = Path("data/processed/diagnostics")


def load_pixels(path, roi=None, preprocessing_config=None):
    """Return the grayscale ROI and a description of the intensity units."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        if preprocessing_config is not None:
            raise ValueError("--preprocessing-config applies to image files, not preprocessed .npy arrays")
        with path.open("rb") as source:
            pixels = np.load(source, allow_pickle=False)
        if not isinstance(pixels, np.ndarray) or pixels.ndim != 2:
            raise ValueError("A .npy input must contain a 2D grayscale array")
        return ROIExtractor().extract(pixels, roi), "Supplied .npy intensity units (no normalisation)"

    frame = FileImageSource().load(path)
    config = PreprocessingConfig.from_json(preprocessing_config or "config/preprocessing.json")
    if preprocessing_config is None and frame.pixels.dtype != np.uint8:
        # Never silently apply the historical 8-bit scale to a 16-bit TIFF.
        config = replace(config, intensity_mode="none")
    return prepare_image_pixels(frame, config, roi)


def prepare_image_pixels(frame, config, roi=None):
    """Shared grayscale/crop/scaling path; no resizing or smoothing."""
    selected_roi = tuple(roi) if roi is not None else config.roi
    processor = IntensityProcessor()
    grayscale = processor.to_grayscale(frame.pixels)
    cropped = ROIExtractor().extract(grayscale, selected_roi)
    pixels = processor.normalize(cropped, config)
    if config.intensity_mode == "fixed":
        units = f"Fixed normalisation: black={config.black_level:g}, scale={config.signal_scale:g}; clipped to [0, 1]"
    else:
        units = "Image intensity units (no normalisation)"
    return pixels, units


def diagnostic_measurements(pixels, config):
    """Use the production estimator and a strict > threshold for inspection."""
    stats = BackgroundEstimator().estimate(pixels, config)
    threshold = stats.level + config.threshold_k * stats.noise
    if not np.isfinite(threshold):
        raise ValueError("Diagnostic threshold is not finite; reduce --threshold-k or rescale input")
    with np.errstate(over="raise", invalid="raise"):
        try:
            deviation = np.abs(pixels.astype(np.float64) - stats.level)
        except FloatingPointError as error:
            raise ValueError("Input intensity range is too large for diagnostic arithmetic") from error
    mask = pixels > threshold
    percentage = 100.0 * np.count_nonzero(mask) / mask.size
    return stats, threshold, deviation, mask, percentage


def get_pyplot(show=False):
    """Load plotting lazily, using a headless backend unless display is requested."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Matplotlib is required for diagnostics; make the requirements.txt dependencies "
            "available in your approved Python environment"
        ) from error
    return plt


def save_comparison(pixels, stats, threshold, deviation, mask, source, units, threshold_k, show=False):
    """Save a four-panel figure under diagnostics, using a new filename each time."""
    plt = get_pyplot(show)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    try:
        first = axes[0, 0].imshow(pixels, cmap="gray", interpolation="nearest")
        axes[0, 0].set_title("Input grayscale ROI (analysis intensities)")
        fig.colorbar(first, ax=axes[0, 0], label="Intensity")
        second = axes[0, 1].imshow(deviation, cmap="magma", vmin=0, interpolation="nearest")
        axes[0, 1].set_title("Absolute deviation |pixel - background|")
        fig.colorbar(second, ax=axes[0, 1], label="Absolute intensity difference")
        axes[1, 0].imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, 0].set_title("Diagnostic mask: pixel > threshold (white)")
        for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
            axis.set_xlabel("x (columns)")
            axis.set_ylabel("y (rows)")
        histogram = axes[1, 1]
        histogram.hist(pixels.ravel(), bins=64, color="slategray", label="ROI pixels")
        histogram.axvline(stats.level, color="tab:blue", linewidth=2,
                          label=f"Background = {stats.level:.6g}")
        histogram.axvline(threshold, color="tab:red", linestyle="--", linewidth=2,
                          label=f"Threshold = {threshold:.6g}")
        histogram.set(title="Intensity histogram", xlabel="Intensity", ylabel="Pixel count")
        histogram.legend(fontsize="small")
        fig.suptitle(
            f"{Path(source).name} — background inspection, NOT ion classification\n"
            f"{units}\nk={threshold_k:g}; noise={stats.noise:.6g}; "
            "global median/MAD may include spatial structure",
            fontsize=10,
        )
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        prefix = f"{Path(source).stem}_{Path(source).suffix.lstrip('.')}_background_"
        # A unique filename preserves both the source and previous diagnostics.
        with tempfile.NamedTemporaryFile(dir=OUTPUT_DIRECTORY, prefix=prefix, suffix=".png", delete=False) as output:
            output_path = Path(output.name)
            try:
                fig.savefig(output, format="png", dpi=150)
            except Exception:
                output_path.unlink(missing_ok=True)
                raise
        if show:
            plt.show()
        return output_path
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="PNG/JPEG/TIFF image or preprocessed 2D .npy array")
    parser.add_argument("--threshold-k", type=float, help="Positive multiplier; defaults to the feature configuration")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--feature-config", type=Path, default=Path("config/feature_extraction.json"))
    parser.add_argument("--preprocessing-config", type=Path, help="Override image scaling/ROI; not used for .npy files")
    parser.add_argument("--show", action="store_true", help="Also open the saved comparison in an interactive window")
    args = parser.parse_args(argv)
    try:
        config = FeatureExtractionConfig.from_json(args.feature_config)
        if args.threshold_k is not None:
            config.threshold_k = args.threshold_k
        config.validate()
        pixels, units = load_pixels(args.image, args.roi, args.preprocessing_config)
        stats, threshold, deviation, mask, percentage = diagnostic_measurements(pixels, config)
        output = save_comparison(
            pixels, stats, threshold, deviation, mask, args.image, units, config.threshold_k, args.show,
        )
    except (OSError, ValueError, TypeError, ImportError, OverflowError, EOFError) as error:
        parser.exit(2, f"error: {error}\n")

    print(f"Source: {args.image}\nROI shape: {pixels.shape}\n{units}")
    print(f"Background level: {stats.level:.9g}")
    print(f"Noise estimate (1.4826 × MAD): {stats.noise:.9g}")
    print(f"Threshold (level + {config.threshold_k:g} × noise): {threshold:.9g}")
    print(f"Pixels above threshold: {percentage:.4f}%")
    print("Diagnostic only: gradients, diffuse signals, display processing and padding can bias median/MAD.")
    if stats.noise == 0:
        print("MAD is zero: the threshold equals the median, even if some pixels differ.")
    print(f"Saved comparison: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
