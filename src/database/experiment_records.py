
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from .parameter_definition import (
    ParameterRole,
    ParameterValue,
)


# --------------------------------------------------
# Experiment enums
# --------------------------------------------------

class SessionMode(str, Enum):
    """Distinguishes simulated and real experiments."""

    SIMULATED = "SIMULATED"
    LABORATORY = "LABORATORY"


class AttemptOutcome(str, Enum):
    """Final assessment of an experimental attempt."""

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    INCOMPLETE = "INCOMPLETE"


class ExperimentPhase(str, Enum):
    """Broad phases of the trapping workflow."""

    SETUP = "SETUP"
    ABLATION = "ABLATION"
    ISOLATION = "ISOLATION"
    ASSESSMENT = "ASSESSMENT"


class EventStatus(str, Enum):
    """Status of a recorded operation."""

    REQUESTED = "REQUESTED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    COMPLETED = "COMPLETED"
    REPORTED_COMPLETED = "REPORTED_COMPLETED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    UNVERIFIED = "UNVERIFIED"


class ParameterSource(str, Enum):
    """How a particular parameter value was obtained."""

    MANUAL = "MANUAL"
    CONFIGURATION = "CONFIGURATION"
    REQUESTED = "REQUESTED"
    REPORTED_APPLIED = "REPORTED_APPLIED"
    DEVICE_READBACK = "DEVICE_READBACK"
    IMPORTED = "IMPORTED"
    SIMULATED = "SIMULATED"


# --------------------------------------------------
# Input structures
# --------------------------------------------------

@dataclass(frozen=True)
class ParameterEntry:
    """
    One parameter value supplied to the logger.

    measured_at:
        Optional time at which the value was observed,
        rather than when it was entered into the database.
    """

    parameter_id: str
    value: ParameterValue
    source: ParameterSource
    measured_at: datetime | None = None


# --------------------------------------------------
# Retrieved database records
# --------------------------------------------------

@dataclass(frozen=True)
class SessionRecord:
    """One laboratory or simulated experiment session."""

    session_id: str
    operator: str
    mode: SessionMode
    started_at: datetime
    ended_at: datetime | None
    notes: str | None

    @property
    def is_active(self) -> bool:
        return self.ended_at is None


@dataclass(frozen=True)
class AttemptRecord:
    """One trapping attempt within a session."""

    attempt_id: str
    session_id: str
    started_at: datetime
    ended_at: datetime | None
    outcome: AttemptOutcome | None
    notes: str | None

    @property
    def is_active(self) -> bool:
        return self.ended_at is None


@dataclass(frozen=True)
class EventRecord:
    """One event in an experimental timeline."""

    event_id: str
    attempt_id: str
    sequence_number: int
    timestamp: datetime

    phase: ExperimentPhase
    event_type: str
    status: EventStatus

    details: dict[str, Any]

    parent_event_id: str | None
    before_observation_id: str | None
    after_observation_id: str | None


@dataclass(frozen=True)
class ParameterValueRecord:
    """A recorded parameter and its provenance."""

    value_id: str
    event_id: str

    parameter_id: str
    display_name: str
    unit: str | None
    role: ParameterRole

    value: ParameterValue
    source: ParameterSource

    recorded_at: datetime
    measured_at: datetime | None

    @property
    def effective_at(self) -> datetime:
        """
        Best available time associated with the value.

        Falls back to recording time when the actual
        measurement time is unavailable.
        """
        return self.measured_at or self.recorded_at


@dataclass(frozen=True)
class TimelineEntry:
    """One event together with its associated parameters."""

    event: EventRecord
    parameters: tuple[ParameterValueRecord, ...]




# ---- observations ------------------------

class IonLabel(str, Enum):
    """Researcher's assessment of an observed ion state."""

    NONE = "NONE"
    SINGLE = "SINGLE"
    MULTIPLE = "MULTIPLE"
    CLOUD = "CLOUD"
    UNCERTAIN = "UNCERTAIN"


class LabelStatus(str, Enum):
    """Level of confidence or verification of a label."""

    UNREVIEWED = "UNREVIEWED"
    VISUAL_ESTIMATE = "VISUAL_ESTIMATE"
    EXPERIMENTALLY_VERIFIED = "EXPERIMENTALLY_VERIFIED"


@dataclass(frozen=True)
class ObservationRecord:
    """
    A persistent scientific camera observation.

    Contains metadata and analysis results.
    Original image pixels are loaded separately through
    ObservationStorage.
    """

    observation_id: str
    attempt_id: str
    event_id: str

    source_id: str
    image_path: str
    captured_at: datetime

    image_shape: tuple[int, ...]
    image_dtype: str

    camera_metadata: dict[str, Any]
    roi: tuple[int, int, int, int] | None

    researcher_label: IonLabel | None
    label_status: LabelStatus

    predicted_label: IonLabel | None

    features: tuple[float | None, ...] | None
    feature_version: str | None

    analysis_config: dict[str, Any] | None

    quality_flags: tuple[str, ...]

    notes: str | None

    @property
    def is_labelled(self) -> bool:
        """Whether a researcher has assigned a label."""

        return self.researcher_label is not None

    @property
    def has_features(self) -> bool:
        """Whether feature extraction results are available."""

        return self.features is not None
