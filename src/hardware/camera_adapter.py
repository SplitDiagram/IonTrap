
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraCapture:
    """
    One frame acquired from a camera.

    pixels:
        Original acquired image, without display processing.

    source_id:
        Identifier describing the frame's source.

    captured_at:
        Time associated with acquisition of the frame.

    metadata:
        Camera settings and other acquisition information.
    """

    pixels: np.ndarray
    source_id: str
    captured_at: datetime

    metadata: dict[str, Any] = field(
        default_factory=dict
    )


class CameraAdapter(ABC):
    """
    Common interface for simulated and physical cameras.

    Camera-specific acquisition and streaming behaviour
    is handled by the individual implementations.
    """

    @abstractmethod
    def connect(self) -> None:
        """Connect to and initialise the camera."""
        pass

    @abstractmethod
    def capture_image(self) -> CameraCapture:
        """Retrieve the next available raw camera frame."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Release the camera and its resources."""
        pass
