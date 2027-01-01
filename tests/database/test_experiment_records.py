"""Experiment records and their relationship to schema v1."""

import re
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from src.database.database_schema import SCHEMA_STATEMENTS
from src.database.experiment_records import (
    AttemptOutcome, AttemptRecord, EventRecord, EventStatus, ExperimentPhase,
    ParameterEntry, ParameterSource, ParameterValueRecord, SessionMode,
    SessionRecord, TimelineEntry, IonLabel, LabelStatus, ObservationRecord,
)
from src.database.parameter_definition import ParameterRole


NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)
EARLIER = NOW - timedelta(minutes=2)


@pytest.mark.parametrize("column,enum", [
    ("mode", SessionMode), ("outcome", AttemptOutcome), ("phase", ExperimentPhase),
    ("status", EventStatus), ("source", ParameterSource),
    ("researcher_label", IonLabel), ("predicted_label", IonLabel), ("label_status", LabelStatus),
])
def test_schema_enums(column, enum):
    schema = "\n".join(SCHEMA_STATEMENTS)
    check = re.search(rf"\b{column}\s+IN\s*\(([^)]*)\)", schema)
    assert check
    assert set(re.findall("'([^']+)'", check.group(1))) == {item.value for item in enum}


def test_observation_fields_and_review_state():
    record = ObservationRecord(
        observation_id="obs", attempt_id="attempt", event_id="capture",
        source_id="sample", image_path="observations/obs.npy", captured_at=EARLIER,
        image_shape=(6, 8), image_dtype="uint16", camera_metadata={"gain": None},
        roi=(1, 2, 5, 4), researcher_label=None, label_status=LabelStatus.UNREVIEWED,
        predicted_label=None, features=None, feature_version=None, analysis_config=None,
        quality_flags=(), notes="sample",
    )
    assert not record.is_labelled and record.researcher_label is None
    assert not record.has_features and record.label_status is LabelStatus.UNREVIEWED
    reviewed = replace(record, researcher_label=IonLabel.UNCERTAIN,
                       label_status=LabelStatus.VISUAL_ESTIMATE,
                       features=(0.0,) * 11 + (None, None), feature_version="v1")
    assert reviewed.is_labelled and reviewed.has_features
    assert reviewed.features[0] == 0 and reviewed.features[-1] is None
    assert reviewed.feature_version == "v1" and reviewed.captured_at == EARLIER
    assert (reviewed.observation_id, reviewed.attempt_id, reviewed.event_id) == ("obs", "attempt", "capture")
    assert reviewed.camera_metadata == {"gain": None} and reviewed.roi == (1, 2, 5, 4)
    assert reviewed.image_shape == (6, 8) and reviewed.image_dtype == "uint16"
    with pytest.raises(FrozenInstanceError):
        reviewed.researcher_label = IonLabel.NONE


def test_session_and_attempt_activity():
    session = SessionRecord("s", "demo", SessionMode.SIMULATED, EARLIER, None, None)
    attempt = AttemptRecord("a", "s", EARLIER, None, None, "start")
    assert session.is_active and attempt.is_active
    assert not replace(session, ended_at=NOW).is_active
    assert not replace(attempt, ended_at=NOW, outcome=AttemptOutcome.SUCCESS).is_active


def test_timeline_and_provenance():
    source = ParameterSource.MANUAL
    entry = ParameterEntry("sample", 2.5, source, EARLIER)
    assert (entry.parameter_id, entry.value, entry.source, entry.measured_at) == (
        "sample", 2.5, source, EARLIER)
    assert ParameterEntry("sample", 1, source).measured_at is None
    value = ParameterValueRecord("v", "e", "sample", "Sample", "u",
                                 ParameterRole.MEASUREMENT, 2.5, source, NOW, EARLIER)
    assert value.effective_at == EARLIER
    assert replace(value, measured_at=None).effective_at == NOW
    assert type(value.value) is float
    assert (value.value, value.source, value.unit, value.role) == (
        2.5, source, "u", ParameterRole.MEASUREMENT)
    event = EventRecord("e", "a", 3, NOW, ExperimentPhase.SETUP, "CHECK",
                        EventStatus.VERIFIED, {}, "parent", "before", "after")
    timeline = TimelineEntry(event, (value,))
    assert timeline.event is event and timeline.parameters == (value,)
    assert (event.event_id, event.attempt_id, event.sequence_number, event.phase,
            event.status) == (value.event_id, "a", 3, ExperimentPhase.SETUP, EventStatus.VERIFIED)
    assert (event.parent_event_id, event.before_observation_id,
            event.after_observation_id) == ("parent", "before", "after")


@pytest.mark.parametrize("record", [
    ParameterEntry("sample", 1, ParameterSource.MANUAL),
    SessionRecord("s", "demo", SessionMode.SIMULATED, NOW, None, None),
    AttemptRecord("a", "s", NOW, None, None, None),
    EventRecord("e", "a", 1, NOW, ExperimentPhase.SETUP, "X", EventStatus.FAILED,
                {}, None, None, None),
    ParameterValueRecord("v", "e", "sample", "Sample", None, ParameterRole.CONTROL,
                         1, ParameterSource.MANUAL, NOW, None),
    TimelineEntry(EventRecord("e", "a", 1, NOW, ExperimentPhase.SETUP, "X",
                              EventStatus.FAILED, {}, None, None, None), ()),
])
def test_frozen(record):
    field = next(iter(vars(record)))
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, None)
