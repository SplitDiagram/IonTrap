"""Version-one storage contract, independent of future workflow and registry rules."""

from collections import defaultdict
import json
import sqlite3

import pytest

from src.database.database_schema import REQUIRED_TABLES, SCHEMA_VERSION
from src.database.experiment_database import ExperimentDatabase


STAMP = "2026-01-01T00:00:00+00:00"
LATER = "2026-01-01T00:01:00+00:00"
LAYOUT = {
    "sessions": ("session_id operator mode started_at", "ended_at notes"),
    "attempts": ("attempt_id session_id started_at", "ended_at outcome notes"),
    "events": ("event_id attempt_id sequence_number timestamp phase event_type status details",
               "parent_event_id before_observation_id after_observation_id"),
    "observations": ("observation_id attempt_id event_id source_id image_path captured_at image_shape "
                     "image_dtype camera_metadata label_status quality_flags",
                     "roi researcher_label predicted_label features feature_version analysis_config notes"),
    "parameter_definitions": ("parameter_id display_name data_type role", "unit description"),
    "parameter_values": ("value_id event_id parameter_id value source", "measured_at"),
}
FOREIGN_KEYS = {
    ("attempts", "session_id", "sessions", "session_id"),
    ("events", "attempt_id", "attempts", "attempt_id"),
    ("events", "attempt_id parent_event_id", "events", "attempt_id event_id"),
    ("events", "attempt_id before_observation_id", "observations", "attempt_id observation_id"),
    ("events", "attempt_id after_observation_id", "observations", "attempt_id observation_id"),
    ("observations", "attempt_id event_id", "events", "attempt_id event_id"),
    ("parameter_values", "event_id", "events", "event_id"),
    ("parameter_values", "parameter_id", "parameter_definitions", "parameter_id"),
}
INDEXES = {
    "idx_attempts_session": ("attempts", "session_id"),
    "idx_events_parent": ("events", "attempt_id parent_event_id"),
    "idx_events_before_observation": ("events", "attempt_id before_observation_id"),
    "idx_events_after_observation": ("events", "attempt_id after_observation_id"),
    "idx_observations_label": ("observations", "researcher_label label_status"),
    "idx_parameter_values_event": ("parameter_values", "event_id"),
    "idx_parameter_values_parameter": ("parameter_values", "parameter_id"),
}


@pytest.fixture
def db():
    with ExperimentDatabase(":memory:") as database, database.transaction() as connection:
        yield connection


def insert(db, table, **values):
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    db.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values()))


def event(db, identifier, attempt="a", sequence=1, **extra):
    insert(db, "events", event_id=identifier, attempt_id=attempt, sequence_number=sequence,
           timestamp=STAMP, phase="SETUP", event_type="NEW_SYNTHETIC_EVENT", status="COMPLETED", **extra)


def observe(db, identifier="obs", attempt="a", event_id="first", **extra):
    insert(db, "observations", observation_id=identifier, attempt_id=attempt, event_id=event_id,
           source_id="synthetic", image_path="placeholders/raw.npy", captured_at=LATER,
           image_shape="[7, 11]", image_dtype="uint16", **extra)


@pytest.fixture
def populated(db):
    insert(db, "sessions", session_id="session", operator="tester", mode="SIMULATED", started_at=STAMP)
    for attempt, identifier in (("a", "first"), ("b", "other")):
        insert(db, "attempts", attempt_id=attempt, session_id="session", started_at=STAMP)
        event(db, identifier, attempt)
    insert(db, "parameter_definitions", parameter_id="knob", display_name="Knob",
           data_type="FLOAT", role="CONTROL")
    return db


def test_application_tables_and_version(db):
    names = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*'")
    assert {row[0] for row in names} == set(REQUIRED_TABLES) == set(LAYOUT)
    assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 1


@pytest.mark.parametrize("table", LAYOUT)
def test_exact_columns_types_nullability_and_primary_key(db, table):
    required, optional = (fields.split() for fields in LAYOUT[table])
    columns = db.execute("SELECT * FROM pragma_table_info(?)", (table,)).fetchall()
    assert {col["name"] for col in columns} == set(required + optional)
    assert [col["name"] for col in columns if col["pk"]] == required[:1]
    assert {col["name"] for col in columns if col["notnull"]} == set(required)
    for col in columns:
        assert col["type"] == ("INTEGER" if col["name"] == "sequence_number" else "TEXT")


def test_foreign_keys_preserve_composite_column_pairings(db):
    relationships = set()
    for table in LAYOUT:
        groups = defaultdict(list)
        for row in db.execute("SELECT * FROM pragma_foreign_key_list(?) ORDER BY id, seq", (table,)):
            groups[row["id"]].append(row)
        for group in groups.values():
            relationships.add((table, " ".join(row["from"] for row in group), group[0]["table"],
                               " ".join(row["to"] for row in group)))
    assert relationships == FOREIGN_KEYS


def test_named_indexes_and_unique_access_paths(db):
    named, unique = {}, set()
    for table in LAYOUT:
        for index in db.execute("SELECT * FROM pragma_index_list(?)", (table,)):
            columns = db.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index["name"],))
            key = (table, " ".join(row[0] for row in columns))
            if index["origin"] == "c":
                named[index["name"]] = key
            if index["origin"] == "u":
                unique.add(key)
    assert named == INDEXES
    assert unique == {("events", "attempt_id sequence_number"), ("events", "attempt_id event_id"),
                      ("observations", "event_id"), ("observations", "attempt_id observation_id")}


def test_session_modes_and_unique_ids(populated):
    insert(populated, "sessions", session_id="lab", operator="tester", mode="LABORATORY", started_at=STAMP)
    assert dict(populated.execute("SELECT session_id, mode FROM sessions")) == {
        "session": "SIMULATED", "lab": "LABORATORY",
    }
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        insert(populated, "sessions", session_id="lab", operator="tester", mode="SIMULATED", started_at=STAMP)


@pytest.mark.parametrize("mode", [{}, {"mode": None}, {"mode": "UNKNOWN"}])
def test_session_requires_valid_mode(db, mode):
    with pytest.raises(sqlite3.IntegrityError):
        insert(db, "sessions", session_id="bad", operator="tester", started_at=STAMP, **mode)


def test_attempt_requires_session_and_blocks_parent_deletion(populated):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        insert(populated, "attempts", attempt_id="orphan", session_id="missing", started_at=STAMP)
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        populated.execute("DELETE FROM sessions WHERE session_id = ?", ("session",))


@pytest.mark.parametrize("outcome,end", [("UNKNOWN", LATER), ("SUCCESS", None), (None, LATER)])
def test_attempt_outcome_and_end_must_agree(populated, outcome, end):
    with pytest.raises(sqlite3.IntegrityError):
        populated.execute("UPDATE attempts SET outcome=?, ended_at=? WHERE attempt_id='a'", (outcome, end))


@pytest.mark.parametrize("outcome", ["SUCCESS", "FAILED", "ABORTED", "INCOMPLETE"])
def test_closed_attempt_outcomes(populated, outcome):
    populated.execute("UPDATE attempts SET outcome=?, ended_at=? WHERE attempt_id='a'", (outcome, LATER))
    assert populated.execute("SELECT outcome FROM attempts WHERE attempt_id='a'").fetchone()[0] == outcome


@pytest.mark.parametrize("sequence", [0, -1, 2.5, "two", None])
def test_sequences_require_positive_stored_integers(populated, sequence):
    with pytest.raises(sqlite3.IntegrityError):
        event(populated, "bad", sequence=sequence)


def test_event_sequence_is_unique_per_attempt_and_type_is_extensible(populated):
    assert dict(populated.execute("SELECT attempt_id, sequence_number FROM events")) == {"a": 1, "b": 1}
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        event(populated, "duplicate", sequence=1)
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        event(populated, "orphan", attempt="missing")
    row = populated.execute("SELECT event_type, details FROM events WHERE event_id='first'").fetchone()
    assert tuple(row) == ("NEW_SYNTHETIC_EVENT", "{}")


@pytest.mark.parametrize("field,value", [
    ("phase", "UNKNOWN"), ("status", "OK"), ("event_type", " "), ("event_type", ""),
    ("parent_event_id", "other"), ("parent_event_id", "first"), ("parent_event_id", "missing"),
])
def test_invalid_event_fields_and_parents(populated, field, value):
    with pytest.raises(sqlite3.IntegrityError):
        populated.execute(f"UPDATE events SET {field}=? WHERE event_id='first'", (value,))


def test_related_actions_allow_failure_and_uncertainty_without_closing_attempt(populated):
    for sequence, status in enumerate(("FAILED", "UNVERIFIED"), start=2):
        event(populated, status, sequence=sequence, parent_event_id="first")
        populated.execute("UPDATE events SET status=? WHERE event_id=?", (status, status))
    rows = populated.execute(
        "SELECT status, outcome FROM events JOIN attempts USING(attempt_id) "
        "WHERE parent_event_id='first' ORDER BY sequence_number"
    )
    assert [tuple(row) for row in rows] == [("FAILED", None), ("UNVERIFIED", None)]


@pytest.mark.parametrize("reference", ["before_observation_id", "after_observation_id"])
def test_observation_links_can_be_added_later_but_not_across_attempts(populated, reference):
    event(populated, "action", sequence=2)
    observe(populated)
    observe(populated, "foreign", "b", "other")
    update = f"UPDATE events SET {reference}=? WHERE event_id='action'"
    populated.execute(update, ("obs",))
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        populated.execute(update, ("foreign",))
    assert populated.execute(f"SELECT {reference} FROM events WHERE event_id='action'").fetchone()[0] == "obs"


def test_observation_event_must_exist_in_attempt_and_be_unique(populated):
    for identifier in ("missing", "other"):
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            observe(populated, event_id=identifier)
    observe(populated)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        observe(populated, "second")


def test_unreviewed_raw_observation_requires_no_analysis(populated):
    observe(populated)
    row = populated.execute("SELECT * FROM observations").fetchone()
    assert (row["image_path"], row["image_dtype"], row["captured_at"]) == ("placeholders/raw.npy", "uint16", LATER)
    assert json.loads(row["image_shape"]) == [7, 11]
    assert row["label_status"] == "UNREVIEWED"
    assert all(row[name] is None for name in ("researcher_label", "predicted_label", "features",
                                              "feature_version", "analysis_config", "roi"))
    assert (row["camera_metadata"], row["quality_flags"]) == ("{}", "[]")


@pytest.mark.parametrize("status", ["VISUAL_ESTIMATE", "EXPERIMENTALLY_VERIFIED"])
def test_observation_analysis_round_trip_and_independent_labels(populated, status):
    metadata = {"roi": [0, 1, 5, 4], "camera_metadata": {"synthetic": True},
                "features": list(range(11)) + [None, None], "analysis_config": {"version": 1},
                "quality_flags": ["example"]}
    observe(populated, researcher_label="MULTIPLE", predicted_label="SINGLE", label_status=status,
            feature_version="demo-v1", **{name: json.dumps(value) for name, value in metadata.items()})
    row = populated.execute("SELECT * FROM observations").fetchone()
    assert (row["researcher_label"], row["predicted_label"], row["label_status"]) == ("MULTIPLE", "SINGLE", status)
    assert row["feature_version"] == "demo-v1"
    assert {name: json.loads(row[name]) for name in metadata} == metadata


@pytest.mark.parametrize("fields", [
    {"predicted_label": "UNKNOWN"}, {"researcher_label": "BAD", "label_status": "VISUAL_ESTIMATE"},
    {"researcher_label": "SINGLE"}, {"label_status": "EXPERIMENTALLY_VERIFIED"},
    {"label_status": "VISUAL_ESTIMATE"}, {"label_status": "UNKNOWN", "researcher_label": "NONE"},
])
def test_inconsistent_or_invalid_labels(populated, fields):
    with pytest.raises(sqlite3.IntegrityError):
        observe(populated, **fields)


@pytest.mark.parametrize("data_type,role", [("NUMBER", "CONTROL"), ("FLOAT", "UNKNOWN")])
def test_invalid_parameter_definition(db, data_type, role):
    with pytest.raises(sqlite3.IntegrityError):
        insert(db, "parameter_definitions", parameter_id="test", display_name="Test", data_type=data_type, role=role)


def test_new_parameter_roles_require_no_schema_change(populated):
    version = populated.execute("PRAGMA schema_version").fetchone()[0]
    for name, datatype, role in [("count", "INTEGER", "CONFIGURATION"), ("reading", "FLOAT", "MEASUREMENT")]:
        insert(populated, "parameter_definitions", parameter_id=name, display_name=name, data_type=datatype, role=role)
    assert dict(populated.execute("SELECT parameter_id, role FROM parameter_definitions")) == {
        "count": "CONFIGURATION", "knob": "CONTROL", "reading": "MEASUREMENT",
    }
    assert populated.execute("PRAGMA schema_version").fetchone()[0] == version


@pytest.mark.parametrize("event_id,parameter,source", [
    ("missing", "knob", "MANUAL"), ("first", "missing", "MANUAL"), ("first", "knob", "UNSUPPORTED"),
])
def test_parameter_value_requires_both_references_and_valid_source(populated, event_id, parameter, source):
    with pytest.raises(sqlite3.IntegrityError):
        insert(populated, "parameter_values", value_id="value", event_id=event_id,
               parameter_id=parameter, value="0", source=source)


def test_parameter_history_preserves_sources_and_measurement_time(populated):
    event(populated, "later", sequence=2)
    readings = [("first", "REQUESTED", "10"), ("first", "REPORTED_APPLIED", "9"),
                ("later", "DEVICE_READBACK", "8"), ("later", "MANUAL", "7")]
    for index, (owner, source, value) in enumerate(readings):
        insert(populated, "parameter_values", value_id=str(index), event_id=owner, parameter_id="knob",
               value=value, source=source, measured_at=LATER if source == "MANUAL" else None)
    rows = populated.execute(
        "SELECT event_id, source, value, timestamp, measured_at FROM parameter_values "
        "JOIN events USING(event_id) WHERE parameter_id='knob' ORDER BY sequence_number, value_id"
    ).fetchall()
    assert [tuple(row[:3]) for row in rows] == readings
    assert tuple(rows[-1][3:]) == (STAMP, LATER)
