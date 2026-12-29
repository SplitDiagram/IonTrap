"""Public logging behaviour and transaction boundaries in temporary databases."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_records import (
    AttemptOutcome, EventStatus, ExperimentPhase, ParameterEntry, ParameterSource, SessionMode,
)
from src.database.parameter_registry import ParameterRegistry


OFFSET = ParameterEntry("offset", 2.5, ParameterSource.MANUAL)
CURRENT = "ablation_current"


def record(logger, attempt_id, **kwargs):
    return logger.record_event(attempt_id, "SETUP", "CUSTOM.ACTION", "COMPLETED", **kwargs)


@pytest.mark.parametrize("mode", list(SessionMode))
def test_session_lifecycle(logger, reader, mode):
    first = logger.start_session("  Demo  ", mode, " Δ ")
    second = logger.start_session("Demo", mode)
    assert first and first != second
    session = reader.get_session(first)
    assert session.is_active and session.mode is mode
    assert (session.operator, session.notes) == ("Demo", " Δ ")
    assert session.started_at.utcoffset() == timedelta(0)
    logger.end_session(first)
    closed = reader.get_session(first)
    assert not closed.is_active and closed.ended_at.utcoffset() == timedelta(0)
    with pytest.raises(RuntimeError):
        logger.end_session(first)
    with pytest.raises(RuntimeError):
        logger.start_attempt(first)
    assert reader.get_session(second).is_active


@pytest.mark.parametrize("operator,mode,notes,error", [
    ("", "SIMULATED", None, ValueError), ("  ", "SIMULATED", None, ValueError),
    (None, "SIMULATED", None, TypeError), ("Demo", "UNKNOWN", None, ValueError),
    ("Demo", "SIMULATED", 3, TypeError),
])
def test_invalid_session(logger, reader, operator, mode, notes, error):
    with pytest.raises(error):
        logger.start_session(operator, mode, notes)
    assert reader.list_sessions() == []


def test_session_guards(logger, session_id, attempt_id):
    for operation in (logger.end_session, logger.start_attempt):
        with pytest.raises(KeyError):
            operation("missing")
        with pytest.raises(RuntimeError):
            operation(session_id)
    other = logger.start_session("Demo", "SIMULATED")
    assert logger.start_attempt(other) != attempt_id
    logger.end_attempt(attempt_id, "ABORTED")
    assert logger.start_attempt(session_id) != attempt_id


@pytest.mark.parametrize("outcome", list(AttemptOutcome))
def test_attempt_lifecycle(logger, reader, session_id, outcome):
    attempt_id = logger.start_attempt(session_id, "initial")
    active = reader.get_attempt(attempt_id)
    assert active.is_active and active.session_id == session_id and active.notes == "initial"
    logger.end_attempt(attempt_id, outcome, "final")
    closed = reader.get_attempt(attempt_id)
    assert not closed.is_active and closed.outcome is outcome and closed.notes == "final"
    with pytest.raises(RuntimeError):
        logger.end_attempt(attempt_id, outcome)
    with pytest.raises(RuntimeError):
        record(logger, attempt_id)
    start, end = reader.get_attempt_timeline(attempt_id)
    assert start.event.event_type == "ATTEMPT_STARTED"
    assert start.event.timestamp == active.started_at
    assert end.event.event_type == "ATTEMPT_ENDED"
    assert end.event.timestamp == closed.ended_at
    assert end.event.details == {"outcome": outcome.value, "notes": "final"}
    assert (start.event.sequence_number, end.event.sequence_number) == (1, 2)


def test_initial_notes_survive_final_notes(logger, reader, session_id):
    attempt = logger.start_attempt(session_id, "initial")
    logger.end_attempt(attempt, "SUCCESS", "final")
    start, end = reader.get_attempt_timeline(attempt)
    assert start.event.details.get("notes") == "initial"
    assert end.event.details["notes"] == "final"


def test_all_statuses_and_phases_with_equal_timestamps(logger, reader, session_id, monkeypatch):
    monkeypatch.setattr(logger, "_utc_now", lambda: "2025-01-02T00:00:00+00:00")
    phases = list(ExperimentPhase)
    attempt = logger.start_attempt(session_id)
    expected = []
    for index, status in enumerate(EventStatus):
        phase = phases[index % len(phases)]
        event_id = logger.record_event(attempt, phase, " custom.v2 ", status)
        expected.append((event_id, phase, status, "custom.v2"))
    events = [item.event for item in reader.get_attempt_timeline(attempt)]
    assert len({event.timestamp for event in events}) == 1
    assert len({event.event_id for event in events}) == len(events)
    assert [event.sequence_number for event in events] == list(range(1, len(events) + 1))
    assert [(event.event_id, event.phase, event.status, event.event_type)
            for event in events[1:]] == expected
    logger.end_attempt(attempt, "SUCCESS")
    next_attempt = logger.start_attempt(session_id)
    record(logger, next_attempt)
    assert [item.event.sequence_number for item in reader.get_attempt_timeline(next_attempt)] == [1, 2]


@pytest.mark.parametrize("field,value,error", [
    ("event_type", " ATTEMPT_started ", ValueError), ("event_type", "ATTEMPT_ENDED", ValueError),
    ("event_type", " ", ValueError), ("event_type", None, TypeError),
    ("phase", "BAD", ValueError), ("status", "BAD", ValueError),
    ("parent_event_id", 3, TypeError), ("before_observation_id", [], TypeError),
    ("after_observation_id", False, TypeError),
])
def test_invalid_event(logger, attempt_id, field, value, error):
    arguments = dict(phase="SETUP", event_type="NOTE", status="COMPLETED")
    arguments[field] = value
    with pytest.raises(error):
        logger.record_event(attempt_id, **arguments)


@pytest.mark.parametrize("details,error", [
    ([], TypeError), ({"bad": object()}, TypeError), ({1: "value"}, TypeError),
    ({"nested": [{False: 1}]}, TypeError), ({"bad": float("nan")}, ValueError),
    ({"bad": [float("inf")]}, ValueError), ({"bad": -float("inf")}, ValueError),
])
def test_strict_json(logger, attempt_id, details, error):
    with pytest.raises(error):
        record(logger, attempt_id, details=details)


def test_circular_and_mutable_details(logger, reader, attempt_id):
    circular = {}
    circular["self"] = circular
    with pytest.raises(ValueError):
        record(logger, attempt_id, details=circular)
    details = {"Δ": [{"value": None}]}
    record(logger, attempt_id, details=details)
    details["Δ"][0]["value"] = 1
    start, recorded = reader.get_attempt_timeline(attempt_id)
    assert recorded.event.details == {"Δ": [{"value": None}]}


def test_group_encoding_and_registry_boundary(log_db, logger, attempt_id, monkeypatch):
    with log_db.transaction() as connection:
        connection_for_state = connection
    original = ParameterRegistry.get
    lookups = []

    def checked_get(registry, parameter_id):
        assert not connection_for_state.in_transaction
        lookups.append(parameter_id)
        return original(registry, parameter_id)

    monkeypatch.setattr(ParameterRegistry, "get", checked_get)
    entries = [
        ParameterEntry("offset", 3, "REQUESTED"), ParameterEntry("offset", 2.5, "REPORTED_APPLIED"),
        ParameterEntry("ablation_pulses", 7, "CONFIGURATION"), ParameterEntry("flag", False, "SIMULATED"),
        ParameterEntry("message", " Δ ", "MANUAL"),
    ]
    event_id = logger.record_parameters(attempt_id, "SETUP", (entry for entry in entries))
    assert set(lookups) == {entry.parameter_id for entry in entries}
    with log_db.transaction() as connection:
        rows = connection.execute(
            "SELECT parameter_id, source, value FROM parameter_values WHERE event_id = ?", (event_id,)
        ).fetchall()
    assert {tuple(row) for row in rows} == {
        ("offset", "REQUESTED", "3.0"), ("offset", "REPORTED_APPLIED", "2.5"),
        ("ablation_pulses", "CONFIGURATION", "7"), ("flag", "SIMULATED", "false"),
        ("message", "MANUAL", " Δ "),
    }


@pytest.mark.parametrize("entries,error", [
    ([], ValueError), ([object()], TypeError), ([OFFSET, OFFSET], ValueError),
    ([OFFSET, ParameterEntry("unknown", 1, "MANUAL")], KeyError),
    ([ParameterEntry("flag", 1, "MANUAL")], TypeError),
    ([ParameterEntry("offset", None, "MANUAL")], TypeError),
    ([ParameterEntry("offset", 1, "BAD")], ValueError),
    ([ParameterEntry(CURRENT, 1, "MANUAL", datetime(2025, 1, 1))], ValueError),
    ([ParameterEntry(CURRENT, 1, "MANUAL", "today")], TypeError),
])
def test_invalid_group_has_no_event(logger, reader, attempt_id, entries, error):
    with pytest.raises(error):
        logger.record_parameters(attempt_id, "SETUP", entries)
    assert len(reader.get_attempt_timeline(attempt_id)) == 1
    assert reader.get_parameter_history(attempt_id) == []


@pytest.mark.parametrize("source", ["MANUAL", "DEVICE_READBACK", "IMPORTED", "SIMULATED"])
def test_measurement_provenance(logger, reader, attempt_id, source):
    parent = record(logger, attempt_id)
    local = datetime(2020, 1, 2, 1, 30, tzinfo=timezone(timedelta(hours=9, minutes=30)))
    event_id = logger.record_measurement(attempt_id, "ABLATION", CURRENT, 2.5, source,
                                         measured_at=local, parent_event_id=parent)
    entry = reader.get_attempt_timeline(attempt_id)[-1]
    assert entry.event.parent_event_id == parent
    value, = entry.parameters
    assert value.event_id == event_id and value.recorded_at == entry.event.timestamp
    assert value.measured_at.isoformat() == "2020-01-01T16:00:00+00:00"
    assert value.measured_at != value.recorded_at
    assert (value.value, value.unit, value.source) == (2.5, "nA", ParameterSource(source))


@pytest.mark.parametrize("parameter,source", [
    ("offset", "MANUAL"), ("ablation_pulses", "MANUAL"),
    (CURRENT, "REQUESTED"), (CURRENT, "CONFIGURATION"), (CURRENT, "REPORTED_APPLIED"),
])
def test_measurement_restrictions(logger, attempt_id, parameter, source):
    with pytest.raises(ValueError):
        logger.record_measurement(attempt_id, "ABLATION", parameter, 1, source)


def test_no_simulated_values_in_laboratory_mode(logger, reader):
    attempt = logger.start_attempt(logger.start_session("Fictional", "LABORATORY"))
    with pytest.raises(ValueError, match="Simulated"):
        record(logger, attempt, parameters=[OFFSET, ParameterEntry(CURRENT, 1, "SIMULATED")])
    assert len(reader.get_attempt_timeline(attempt)) == 1


@pytest.mark.parametrize("field", ["parent_event_id", "before_observation_id", "after_observation_id"])
def test_invalid_links_leave_no_rows(log_db, logger, reader, attempt_id, observations, field):
    parent = record(logger, attempt_id)
    foreign_id = parent if field == "parent_event_id" else observations[field]
    other = logger.start_attempt(logger.start_session("Other", "SIMULATED"))
    for invalid in ("absent", foreign_id, " "):
        with pytest.raises((sqlite3.IntegrityError, ValueError)):
            record(logger, other, parameters=[OFFSET], **{field: invalid})
    assert len(reader.get_attempt_timeline(other)) == 1
    with log_db.transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM parameter_values").fetchone()[0] == 0
    record(logger, other)
    assert reader.get_attempt_timeline(other)[-1].event.sequence_number == 2


def test_start_rollback(log_db, logger, reader, session_id):
    with log_db.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER stop_start BEFORE INSERT ON events
                              BEGIN SELECT RAISE(ABORT, 'start failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="start failure"):
        logger.start_attempt(session_id)
    assert reader.list_attempts(session_id) == []
    with log_db.transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        connection.execute("DROP TRIGGER stop_start")
    assert logger.start_attempt(session_id)


def test_end_rollback(log_db, logger, reader, attempt_id):
    with log_db.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER stop_end BEFORE UPDATE ON attempts
                              BEGIN SELECT RAISE(ABORT, 'end failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="end failure"):
        logger.end_attempt(attempt_id, "FAILED")
    assert reader.get_attempt(attempt_id).is_active
    assert len(reader.get_attempt_timeline(attempt_id)) == 1
    with log_db.transaction() as connection:
        connection.execute("DROP TRIGGER stop_end")
    logger.end_attempt(attempt_id, "SUCCESS")
    assert reader.get_attempt_timeline(attempt_id)[-1].event.sequence_number == 2


def test_second_value_failure_rolls_back_first_and_event(log_db, logger, reader, attempt_id):
    with log_db.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER stop_second BEFORE INSERT ON parameter_values
                              WHEN EXISTS (SELECT 1 FROM parameter_values WHERE event_id = NEW.event_id)
                              BEGIN SELECT RAISE(ABORT, 'second value'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="second value"):
        record(logger, attempt_id, parameters=[OFFSET, ParameterEntry("flag", True, "MANUAL")])
    with log_db.transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM parameter_values").fetchone()[0] == 0
    assert len(reader.get_attempt_timeline(attempt_id)) == 1
    record(logger, attempt_id, parameters=[OFFSET])
    assert reader.get_attempt_timeline(attempt_id)[-1].event.sequence_number == 2


def test_closed_database(log_db, logger, reader, attempt_id):
    log_db.close()
    with pytest.raises(RuntimeError, match="open"):
        ExperimentLogger(log_db)
    with pytest.raises(RuntimeError, match="closed"):
        record(logger, attempt_id)
    with pytest.raises(RuntimeError, match="closed"):
        reader.get_attempt_timeline(attempt_id)
