"""Exercise both database commands with temporary synthetic databases only."""

from contextlib import closing
import csv
import json
import sqlite3

import pytest

from scripts import demo_experiment_database as demo
from scripts import inspect_database as inspector
from src.database.database_schema import REQUIRED_TABLES, SCHEMA_VERSION


@pytest.fixture
def sample(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "synthetic #1"
    monkeypatch.setattr(demo, "OUTPUT_DIRECTORY", directory)
    demo.main()
    capsys.readouterr()
    return directory / "database_demo.db"


def inspect(path, *options):
    return inspector.main(["--database", str(path), *options])


def test_read_only_connection_and_successful_inspection(sample, capsys):
    before = sample.read_bytes()
    with inspector.read_only(sample) as connection:
        connection.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM sessions")
    assert inspect(sample, "--show-schema") == 0
    output = capsys.readouterr().out
    assert str(sample) in output and f"Schema version: {SCHEMA_VERSION}" in output
    assert "Foreign keys: ok" in output and "SQLite integrity: ok" in output
    assert "Session S1 | SIMULATED" in output and "Session S2 | SIMULATED" in output
    assert "A1: SUCCESS" in output and "A2: FAILED" in output and "A3: INCOMPLETE" in output
    with closing(sqlite3.connect(sample)) as connection:
        for table in REQUIRED_TABLES:
            count = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            assert f"  {table}: {count}" in output.splitlines()
            assert f"CREATE TABLE {table}" in output
    assert sample.read_bytes() == before


def test_timeline_uses_sequence_even_when_time_and_insertion_order_disagree(sample, capsys):
    with closing(sqlite3.connect(sample)) as connection:
        connection.execute("UPDATE events SET sequence_number=10 WHERE event_id='E01'")
        connection.execute("UPDATE events SET details=? WHERE event_id='E02'", (json.dumps({"large": "x"*5000}),))
        connection.commit()
    assert inspect(sample, "--attempt-id", "A1") == 0
    output = capsys.readouterr().out
    assert output.index("[E02]") < output.index("[E09]") < output.index("[E01]")
    assert "x"*100 not in output


def test_attempt_associations_labels_and_provenance(sample, capsys):
    assert inspect(sample, "--session-id", "S1", "--attempt-id", "A1") == 0
    output = capsys.readouterr().out
    assert "Session S2" not in output
    sections = {part.splitlines()[0].split()[-1]: part for part in output.split("### ")[1:]}
    assert "Before: O1" in sections["[E03]"] and "After: O2" in sections["[E03]"]
    assert "Before: O2" in sections["[E06]"] and "After: O3" in sections["[E06]"]
    assert "Observation: O2" in sections["[E05]"]
    assert "MULTIPLE (VISUAL_ESTIMATE) | predicted: UNCERTAIN" in sections["[E05]"]
    assert "SINGLE (EXPERIMENTALLY_VERIFIED) | predicted: not recorded" in sections["[E09]"]
    for identifier in ("[E07]", "[E08]"):
        assert "Parent procedure: E06" in sections[identifier]
    assert "8.0 demo units | CONTROL | REQUESTED" in sections["[E07]"]
    assert "7.9 demo units | CONTROL | REPORTED_APPLIED" in sections["[E07]"]
    assert "DEVICE_READBACK" in sections["[E08]"]
    assert f"MANUAL | measured: {demo.stamp(5)}" in sections["[E04]"]
    assert demo.stamp(6) in sections["[E04]"]


def test_session_selection_defaults_to_its_first_attempt(sample, capsys):
    assert inspect(sample, "--session-id", "S2") == 0
    output = capsys.readouterr().out
    assert "Session S1" not in output and "Attempt A3" in output
    assert "UNVERIFIED" in output and "Outcome: INCOMPLETE" in output


@pytest.mark.parametrize("options,reason", [
    (["--session-id", "unknown"], "Unknown session"),
    (["--attempt-id", "unknown"], "Unknown attempt"),
    (["--session-id", "S1", "--attempt-id", "A3"], "Unknown attempt"),
    (["--attempt-id", "A1' OR 1=1 --"], "Unknown attempt"),
])
def test_unknown_or_mismatched_selection(sample, capsys, options, reason):
    with pytest.raises(SystemExit) as caught:
        inspect(sample, *options)
    assert caught.value.code == 2 and reason in capsys.readouterr().err


def test_missing_database_is_not_created(tmp_path, capsys):
    path = tmp_path / "absent" / "experiment.db"
    with pytest.raises(SystemExit) as caught:
        inspect(path)
    assert caught.value.code == 2 and "not found" in capsys.readouterr().err
    assert not path.parent.exists()


@pytest.mark.parametrize("version", [0, SCHEMA_VERSION, SCHEMA_VERSION + 1])
def test_unrelated_or_incompatible_schema_is_untouched(tmp_path, capsys, version):
    path = tmp_path / "unrelated.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE example (name TEXT)")
        connection.execute(f"PRAGMA user_version = {version}")
    before = path.read_bytes()
    with pytest.raises(SystemExit) as caught:
        inspect(path)
    message = "Missing required tables" if version == SCHEMA_VERSION else "Incompatible schema version"
    assert caught.value.code == 2 and message in capsys.readouterr().err
    assert path.read_bytes() == before


def test_inspector_reports_existing_foreign_key_violation(sample, capsys):
    with closing(sqlite3.connect(sample)) as connection:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("UPDATE attempts SET session_id='missing' WHERE attempt_id='A3'")
        connection.commit()
    assert inspect(sample) == 1
    assert "Foreign keys: 1 violation" in capsys.readouterr().out


def test_exports_match_database_including_ids_and_nulls(sample):
    with closing(sqlite3.connect(sample)) as connection:
        for table in REQUIRED_TABLES:
            with (sample.parent / f"{table}.csv").open(newline="", encoding="utf-8") as handle:
                header, *rows = csv.reader(handle)
            result = connection.execute(f"SELECT * FROM {table}")
            assert header == [column[0] for column in result.description]
            expected = [["" if value is None else str(value) for value in row] for row in result]
            assert sorted(rows) == sorted(expected)
        assert connection.execute("SELECT mode FROM sessions").fetchall() == [("SIMULATED",)] * 2
        assert connection.execute("SELECT count(*) FROM attempts").fetchone()[0] == 3
        assert connection.execute("SELECT count(*) FROM parameter_definitions").fetchone()[0] == 8
    for name in ("database_schema.md", "experiment_timeline.md", "database_inspection_notes.md"):
        assert (sample.parent / name).stat().st_size > 0


def test_repeat_demo_preserves_prior_outputs(sample):
    original = {path: path.read_bytes() for path in sample.parent.iterdir()}
    demo.main()
    assert all(path.read_bytes() == content for path, content in original.items())
    assert len(list(sample.parent.glob("run-*/database_demo.db"))) == 1


def test_demo_preserves_unrelated_database(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "OUTPUT_DIRECTORY", tmp_path)
    path = tmp_path / "database_demo.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE unrelated (key TEXT)")
    before = path.read_bytes()
    demo.main()
    assert path.read_bytes() == before
