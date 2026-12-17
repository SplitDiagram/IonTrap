
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class CameraCapture:
    """
    One acquired camera frame and its metadata.

    pixels:
        Raw image array, before preprocessing.
    """
    pixels: np.ndarray
    source_id: str
    captured_at: datetime


class CameraAdapter(ABC):
    """Common interface for simulated and real cameras."""

    @abstractmethod
    def connect(self) -> None:
        """Prepare the camera for image acquisition."""
        pass

    @abstractmethod
    def capture_image(self) -> CameraCapture:
        """Acquire and return one camera frame."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Release the camera connection."""
        pass
