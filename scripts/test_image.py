
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing.file_image_source import FileImageSource
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.roi_extractor import ROIExtractor
from src.preprocessing.intensity_processor import IntensityProcessor


def make_preview(pixels, normalized=False):
    """Convert numerical pixels to an 8-bit display image."""
    arr = np.asarray(pixels)

    if arr.ndim == 3:
        arr = arr[:, :, :3].astype(np.float64)
    else:
        arr = arr.astype(np.float64)

    if normalized:
        arr = np.clip(arr, 0, 1) * 255
    else:
        # Display-only contrast scaling.
        # Does NOT modify the scientific pixel data.
        lo, hi = np.min(arr), np.max(arr)

        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255
        else:
            arr = np.clip(arr, 0, 255)

    return Image.fromarray(arr.astype(np.uint8))


def create_comparison(original, roi, prepared, bounds, output_path):
    """Save a side-by-side visualisation."""
    original_img = make_preview(original).convert("RGB")
    cropped_img = make_preview(roi).convert("RGB")
    final_img = make_preview(prepared, normalized=True).convert("RGB")

    if bounds is not None:
        x, y, w, h = bounds
        draw = ImageDraw.Draw(original_img)
        draw.rectangle(
            (x, y, x + w - 1, y + h - 1),
            outline="lime",
            width=3
        )

    images = [original_img, cropped_img, final_img]
    labels = ["Original + ROI", "Cropped ROI", "Prepared image"]

    canvas = Image.new("RGB", (1080, 320), "white")
    draw = ImageDraw.Draw(canvas)

    for i, (img, label) in enumerate(zip(images, labels)):
        img.thumbnail((340, 270))

        x = i * 360 + (360 - img.width) // 2
        y = 35 + (270 - img.height) // 2

        canvas.paste(img, (x, y))
        draw.text((i * 360 + 15, 12), label, fill="black")

    canvas.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--config",
        default="config/preprocessing.json"
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Override the configured ROI"
    )

    args = parser.parse_args()

    source = FileImageSource()
    frame = source.load(args.image)

    config = PreprocessingConfig.from_json(args.config)

    if args.roi is not None:
        config.roi = tuple(args.roi)

    config.validate()

    processor = ImagePreprocessor(config)
    prepared = processor.process(frame)

    # Obtain intermediate crop for visual inspection.
    grayscale = IntensityProcessor().to_grayscale(frame.pixels)
    cropped = ROIExtractor().extract(grayscale, config.roi)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prefix the filename to avoid simple extension collisions.
    stem = Path(args.image).stem
    suffix = Path(args.image).suffix.lower().replace(".", "_")
    name = f"{stem}_{suffix}"

    array_path = output_dir / f"{name}.npy"
    preview_path = output_dir / f"{name}_comparison.png"

    np.save(array_path, prepared.pixels)

    create_comparison(
        frame.pixels,
        cropped,
        prepared.pixels,
        config.roi,
        preview_path
    )

    print("\n--- IMAGE INFORMATION ---")
    print("Source:", frame.source_id)
    print("Original shape:", frame.pixels.shape)
    print("Original dtype:", frame.pixels.dtype)
    print("Original range:", frame.pixels.min(), frame.pixels.max())

    print("\n--- PREPROCESSING ---")
    print("ROI:", config.roi)
    print("Cropped shape:", cropped.shape)
    print("Intensity mode:", config.intensity_mode)
    print("Signal scale:", config.signal_scale)

    print("\n--- OUTPUT ---")
    print("Prepared shape:", prepared.pixels.shape)
    print("Prepared dtype:", prepared.pixels.dtype)
    print("Prepared range:",
          prepared.pixels.min(), prepared.pixels.max())

    if config.intensity_mode == "fixed":
        fraction_clipped = np.mean(prepared.pixels >= 1.0)
        print("Pixels at upper limit:",
              f"{fraction_clipped * 100:.2f}%")

    print("\nSaved NumPy array:", array_path)
    print("Saved visual comparison:", preview_path)


if __name__ == "__main__":
    main()
