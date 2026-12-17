
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ExperimentState(str, Enum):
    """Progress through the initial SLS workflow."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    CHANNELS_CONFIGURED = "channels_configured"
    IDLE_READY = "idle_ready"
    ABLATION_PREPARED = "ablation_prepared"
    FAULT = "fault"


@dataclass(frozen=True)
class ExperimentEvent:
    """One recorded experiment operation."""

    action: str
    success: bool
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    details: dict[str, Any] = field(default_factory=dict)
