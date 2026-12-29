"""History reconstruction, provenance, ordering and external data errors."""

from datetime import datetime, timedelta, timezone

import pytest

from src.database.experiment_records import ParameterEntry, ParameterSource
from src.database.parameter_definition import ParameterRole


CURRENT = "ablation_current"
WHEN = datetime(2025, 1, 1, tzinfo=timezone.utc)


def test_empty_and_sorted_sessions_and_attempts(logger, reader, monkeypatch):
    assert reader.list_sessions() == []
    monkeypatch.setattr(logger, "_utc_now", lambda: WHEN.isoformat())
    first = logger.start_session("First", "SIMULATED")
    second = logger.start_session("Second", "SIMULATED")
    assert reader.list_attempts(first) == []
    one = logger.start_attempt(first)
    logger.end_attempt(one, "SUCCESS")
    two = logger.start_attempt(first)
    monkeypatch.setattr(logger, "_utc_now", lambda: (WHEN + timedelta(days=1)).isoformat())
    newest = logger.start_session("Third", "SIMULATED")
    logger.start_attempt(second)
    assert reader.list_sessions() == [
        reader.get_session(key) for key in [newest, *sorted([first, second])]
    ]
    assert reader.list_attempts(first) == [reader.get_attempt(key) for key in sorted([one, two])]
    assert reader.get_attempt(two).is_active


@pytest.mark.parametrize("method", [
    "get_session", "get_attempt", "list_attempts", "get_attempt_timeline", "get_parameter_history",
])
def test_unknown_history(reader, method):
    with pytest.raises(KeyError):
        getattr(reader, method)("missing")


def test_complete_timeline_and_persistence(log_db, logger, reader, attempt_id, observations):
    parent = logger.record_event(attempt_id, "SETUP", "GROUP", "APPROVED")
    child = logger.record_event(
        attempt_id, "SETUP", "NOTE", "COMPLETED", parent_event_id=parent,
        details={"nested": ["original"]}, **observations,
        parameters=[
            ParameterEntry("message", " Δ ", "MANUAL"), ParameterEntry("flag", True, "MANUAL"),
            ParameterEntry("ablation_pulses", 5, "CONFIGURATION"),
            ParameterEntry("offset", 1.5, "REPORTED_APPLIED"),
        ],
    )
    logger.end_attempt(attempt_id, "SUCCESS")
    with log_db.transaction() as connection:
        changes = connection.total_changes
    timeline = reader.get_attempt_timeline(attempt_id)
    assert [item.event.sequence_number for item in timeline] == list(range(1, 7))
    assert [item.event.event_type for item in timeline] == [
        "ATTEMPT_STARTED", "PLACEHOLDER", "PLACEHOLDER", "GROUP", "NOTE", "ATTEMPT_ENDED",
    ]
    assert [item.event.event_id for item in timeline if item.parameters] == [child]
    event = timeline[4].event
    assert (event.parent_event_id, event.before_observation_id, event.after_observation_id) == (
        parent, "before", "after")
    history = reader.get_parameter_history(attempt_id)
    assert tuple(history) == timeline[4].parameters
    assert all(item.event_id == child for item in history)
    assert {item.parameter_id: (item.value, type(item.value)) for item in history} == {
        "message": (" Δ ", str), "flag": (True, bool), "ablation_pulses": (5, int),
        "offset": (1.5, float),
    }
    offset, = reader.get_parameter_history(attempt_id, "offset")
    assert (offset.display_name, offset.unit, offset.role) == ("Demo offset", "ticks", ParameterRole.CONTROL)
    event.details["nested"].clear()
    pristine = reader.get_attempt_timeline(attempt_id)
    assert pristine[4].event.details == {"nested": ["original"]}
    assert connection.total_changes == changes
    log_db.close()
    log_db.open()
    assert reader.get_attempt_timeline(attempt_id) == pristine


def test_settings_and_attempt_isolation(logger, reader, session_id, attempt_id):
    logger.record_parameters(attempt_id, "SETUP", [
        ParameterEntry("ablation_pulses", 3, "CONFIGURATION"),
        ParameterEntry("offset", 1, "REPORTED_APPLIED"),
        ParameterEntry("flag", False, "MANUAL"),
    ])
    logger.record_parameters(attempt_id, "ISOLATION", [
        ParameterEntry("offset", 2, "REQUESTED"),
        ParameterEntry("offset", 3, "IMPORTED"),
        ParameterEntry("offset", 4, "CONFIGURATION"),
        ParameterEntry(CURRENT, 5, "MANUAL"),
    ])
    known = reader.get_latest_known_parameters(attempt_id)
    assert {key: item.value for key, item in known.items()} == {
        "ablation_pulses": 3, "offset": 1, "flag": False,
    }
    assert known["offset"].source is ParameterSource.REPORTED_APPLIED
    requested = reader.get_latest_requested_parameters(attempt_id)
    assert list(requested) == ["offset"] and requested["offset"].value == 2
    assert list(reader.get_latest_measurements(attempt_id)) == [CURRENT]
    logger.end_attempt(attempt_id, "FAILED")
    fresh = logger.start_attempt(session_id)
    assert reader.get_latest_measurements(fresh) == {}
    assert reader.get_latest_known_parameters(fresh) == {}
    assert reader.get_latest_requested_parameters(fresh) == {}
    assert reader.get_parameter_history(fresh) == []
    logger.record_measurement(fresh, "ABLATION", CURRENT, 10)
    assert reader.get_latest_measurements(attempt_id)[CURRENT].value == 5
    assert reader.get_latest_measurements(fresh)[CURRENT].value == 10


def test_effective_time_then_sequence_then_source(logger, reader, attempt_id):
    first = logger.record_parameters(attempt_id, "ABLATION", [
        ParameterEntry(CURRENT, 1, "MANUAL", WHEN),
        ParameterEntry(CURRENT, 2, "DEVICE_READBACK", WHEN),
        ParameterEntry(CURRENT, 3, "IMPORTED", WHEN),
    ])
    assert reader.get_latest_measurements(attempt_id)[CURRENT].value == 2
    second = logger.record_measurement(attempt_id, "ABLATION", CURRENT, 4, measured_at=WHEN)
    third = logger.record_measurement(attempt_id, "ABLATION", CURRENT, 5,
                                      measured_at=WHEN - timedelta(hours=1))
    assert reader.get_latest_measurements(attempt_id)[CURRENT].event_id == second
    history = reader.get_parameter_history(attempt_id, CURRENT)
    assert [item.event_id for item in history] == [first, first, first, second, third]


@pytest.mark.parametrize("details", ["{", "[]", '{"x":NaN}', '{"x":Infinity}', '{"x":[1e999]}'])
def test_corrupt_details(log_db, reader, attempt_id, details):
    with log_db.transaction() as connection:
        connection.execute("UPDATE events SET details = ? WHERE attempt_id = ?", (details, attempt_id))
    with pytest.raises(ValueError):
        reader.get_attempt_timeline(attempt_id)


@pytest.mark.parametrize("timestamp", ["yesterday", "2025-01-01T12:30:00"])
def test_corrupt_timestamp(log_db, reader, attempt_id, timestamp):
    with log_db.transaction() as connection:
        connection.execute("UPDATE events SET timestamp = ? WHERE attempt_id = ?", (timestamp, attempt_id))
    with pytest.raises(ValueError):
        reader.get_attempt_timeline(attempt_id)


@pytest.mark.parametrize("value", ["bad", "1e999", "1e-9999"])
def test_corrupt_numeric_value(log_db, logger, reader, attempt_id, value):
    event = logger.record_measurement(attempt_id, "ABLATION", CURRENT, 1)
    with log_db.transaction() as connection:
        connection.execute("UPDATE parameter_values SET value = ? WHERE event_id = ?", (value, event))
    with pytest.raises(ValueError):
        reader.get_latest_measurements(attempt_id)


@pytest.mark.parametrize("statement", [
    "UPDATE events SET status = ? WHERE attempt_id = ?",
    "UPDATE events SET phase = ? WHERE attempt_id = ?",
    "UPDATE parameter_values SET source = ? WHERE event_id IN (SELECT event_id FROM events WHERE attempt_id = ?)",
])
def test_external_unsupported_enum(log_db, logger, reader, attempt_id, statement):
    logger.record_measurement(attempt_id, "ABLATION", CURRENT, 1)
    with log_db.transaction() as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        try:
            connection.execute(statement, ("UNKNOWN", attempt_id))
        finally:
            connection.execute("PRAGMA ignore_check_constraints = OFF")
    with pytest.raises(ValueError):
        reader.get_attempt_timeline(attempt_id)
