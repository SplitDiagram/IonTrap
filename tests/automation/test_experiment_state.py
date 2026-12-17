"""Workflow states and experiment event records."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from src.automation.experiment_state import ExperimentEvent, ExperimentState


def test_state_values_are_distinct_and_round_trip():
    for value in ("disconnected", "connected", "channels_configured", "idle_ready",
                  "ablation_prepared", "fault"):
        assert ExperimentState(value) is ExperimentState[value.upper()]


def test_event_defaults_are_timezone_aware_and_independent():
    first = ExperimentEvent("connect_trap", True)
    second = ExperimentEvent("connect_camera", False)
    assert first.timestamp.utcoffset() is not None
    first.details["note"] = "test"
    assert second.details == {}


def test_event_preserves_supplied_metadata_and_freezes_fields():
    timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
    event = ExperimentEvent("capture_image", False, timestamp, {"error": "no frame"})
    assert event.action == "capture_image"
    assert event.success is False
    assert event.timestamp == timestamp
    assert event.details == {"error": "no frame"}
    with pytest.raises(FrozenInstanceError):
        event.success = True
