
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PreprocessingConfig:
    """
    Configuration for the image preprocessing pipeline.

    ROI format: (x, y, width, height)
    ROI=None means use the full image.
    """

    roi: tuple[int, int, int, int] | None = None
    output_size: tuple[int, int] = (160, 160)
    intensity_mode: str = "fixed"
    black_level: float = 0.0
    signal_scale: float = 255.0
    preprocessing_version: str = "v1"

    def validate(self) -> None:
        if self.roi is not None:
            if len(self.roi) != 4:
                raise ValueError("ROI must contain four values")

            x, y, width, height = self.roi

            if any(
                not isinstance(v, int) or isinstance(v, bool)
                for v in self.roi
            ):
                raise ValueError("ROI values must be integers")

            if x < 0 or y < 0 or width <= 0 or height <= 0:
                raise ValueError("ROI coordinates or size are invalid")

        if len(self.output_size) != 2:
            raise ValueError("output_size must contain two values")

        if any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in self.output_size
        ):
            raise ValueError("Output dimensions must be positive integers")

        if self.intensity_mode not in ("fixed", "none"):
            raise ValueError(
                "intensity_mode must be 'fixed' or 'none'"
            )

        if not (float("-inf") < self.black_level < float("inf")):
            raise ValueError("black_level must be finite")

        if (
            not isinstance(self.preprocessing_version, str)
            or not self.preprocessing_version
        ):
            raise ValueError(
                "preprocessing_version must be a non-empty string"
            )

        if not (0 < self.signal_scale < float("inf")):
            raise ValueError("signal_scale must be positive and finite")

    @classmethod
    def from_json(cls, path: str | Path) -> "PreprocessingConfig":
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            settings = json.load(file)

        if settings.get("roi") is not None:
            settings["roi"] = tuple(settings["roi"])

        if "output_size" in settings:
            settings["output_size"] = tuple(settings["output_size"])

        config = cls(**settings)
        config.validate()

        return config
