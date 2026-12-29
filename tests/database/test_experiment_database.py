"""Connection lifecycle, initialisation safeguards and transaction boundaries."""

from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from src.database import experiment_database
from src.database.database_schema import REQUIRED_TABLES, SCHEMA_VERSION
from src.database.experiment_database import ExperimentDatabase


def insert_session(connection, identifier):
    connection.execute(
        "INSERT INTO sessions(session_id, operator, mode, started_at) VALUES (?, ?, ?, ?)",
        (identifier, "synthetic", "SIMULATED", "2026-01-01T00:00:00Z"),
    )


def session_ids(connection):
    return [row[0] for row in connection.execute("SELECT session_id FROM sessions ORDER BY session_id")]


@pytest.mark.parametrize("path_type", [str, Path])
def test_file_creation_and_persistence_without_schema_rebuild(tmp_path, path_type):
    path = tmp_path / "new" / "nested" / "experiments.db"
    with ExperimentDatabase(path_type(path)) as database:
        assert database.path == str(path)
        assert database.is_open and path.is_file()
        assert database.schema_version == SCHEMA_VERSION
        with database.transaction() as connection:
            insert_session(connection, "saved")
            schema_cookie = connection.execute("PRAGMA schema_version").fetchone()[0]
    assert not database.is_open
    with database as reopened:
        assert reopened is database and reopened.is_open
        with reopened.transaction() as connection:
            assert connection.execute("PRAGMA schema_version").fetchone()[0] == schema_cookie
            row = connection.execute("SELECT * FROM sessions").fetchone()
            assert isinstance(row, sqlite3.Row)
            assert row["session_id"] == "saved"


@pytest.mark.parametrize("path", [None, 42, False, b"file.db", []])
def test_invalid_path_type(path):
    with pytest.raises(TypeError, match="database_path"):
        ExperimentDatabase(path)


@pytest.mark.parametrize("path", ["", "  ", "\t\n"])
def test_blank_path(path):
    with pytest.raises(ValueError, match="empty"):
        ExperimentDatabase(path)


def test_memory_database_and_idempotent_open_close():
    database = ExperimentDatabase(":memory:")
    assert database.is_open and database.path == ":memory:"
    with database.transaction() as connection:
        insert_session(connection, "temporary")
    database.open()
    with database.transaction() as connection:
        assert session_ids(connection) == ["temporary"]
    database.close()
    database.close()
    assert not database.is_open
    with pytest.raises(RuntimeError, match="closed"):
        with database.transaction():
            pytest.fail("Entered a closed database transaction")
    with pytest.raises(RuntimeError, match="closed"):
        _ = database.schema_version
    with database:
        assert database.schema_version == SCHEMA_VERSION
        with database.transaction() as connection:
            assert session_ids(connection) == []


def test_context_exit_closes_connection_and_propagates_error():
    database = ExperimentDatabase(":memory:")
    error = RuntimeError("context failure")
    with pytest.raises(RuntimeError) as caught:
        with database:
            raise error
    assert caught.value is error
    assert not database.is_open


def test_foreign_keys_enforced_on_every_connection(tmp_path):
    database = ExperimentDatabase(tmp_path / "keys.db")
    for _ in range(2):
        with database, database.transaction() as connection:
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
                connection.execute(
                    "INSERT INTO attempts(attempt_id, session_id, started_at) VALUES (?, ?, ?)",
                    ("orphan", "missing", "2026-01-01T00:00:00Z"),
                )


def test_commit_visible_to_another_connection_only_after_exit(tmp_path):
    path = tmp_path / "commit.db"
    with ExperimentDatabase(path) as database, closing(sqlite3.connect(path)) as reader:
        with database.transaction() as connection:
            insert_session(connection, "first")
            insert_session(connection, "second")
            assert connection.in_transaction
            assert session_ids(reader) == []
        assert session_ids(reader) == ["first", "second"]


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, sqlite3.IntegrityError])
def test_entire_transaction_rolls_back_and_connection_remains_usable(error_type):
    with ExperimentDatabase(":memory:") as database:
        with database.transaction() as connection:
            insert_session(connection, "original")
        with pytest.raises(error_type) as caught:
            with database.transaction() as connection:
                insert_session(connection, "first")
                insert_session(connection, "second")
                if error_type is sqlite3.IntegrityError:
                    insert_session(connection, "original")
                else:
                    raise error_type("deliberate interruption")
        if error_type is not sqlite3.IntegrityError:
            assert str(caught.value) == "deliberate interruption"
        with database.transaction() as connection:
            assert session_ids(connection) == ["original"]
            insert_session(connection, "retry")
        with database.transaction() as connection:
            assert session_ids(connection) == ["original", "retry"]


def test_commit_time_constraint_failure_also_rolls_back():
    with ExperimentDatabase(":memory:") as database:
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            with database.transaction() as connection:
                connection.execute("PRAGMA defer_foreign_keys = ON")
                insert_session(connection, "discard")
                connection.execute(
                    "INSERT INTO attempts(attempt_id, session_id, started_at) VALUES (?, ?, ?)",
                    ("attempt", "missing", "2026-01-01T00:00:00Z"),
                )
                assert connection.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1
        with database.transaction() as connection:
            assert session_ids(connection) == []
            assert connection.execute("SELECT count(*) FROM attempts").fetchone()[0] == 0


def test_nested_transaction_and_close_do_not_disturb_outer_transaction():
    with ExperimentDatabase(":memory:") as database:
        with database.transaction() as connection:
            insert_session(connection, "before")
            with pytest.raises(RuntimeError, match="Nested"):
                with database.transaction():
                    pytest.fail("Nested transaction accepted")
            with pytest.raises(RuntimeError, match="active transaction"):
                database.close()
            assert database.is_open and connection.in_transaction
            insert_session(connection, "after")
        with database.transaction() as connection:
            assert session_ids(connection) == ["after", "before"]


@pytest.mark.parametrize("version, message", [
    (0, "unversioned"), (SCHEMA_VERSION + 1, "Unsupported"), (SCHEMA_VERSION, "missing required tables"),
])
def test_rejected_database_unchanged_and_failed_connection_closed(tmp_path, monkeypatch, version, message):
    path = tmp_path / "existing.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE unrelated (name TEXT)")
        connection.execute("INSERT INTO unrelated VALUES (?)", ("preserve me",))
        connection.execute(f"PRAGMA user_version = {version}")
        connection.commit()
    before = path.read_bytes()
    connect = sqlite3.connect
    opened = []

    def track_connection(*args, **kwargs):
        opened.append(connect(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    with pytest.raises(RuntimeError, match=message):
        ExperimentDatabase(path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")
    assert path.read_bytes() == before


def test_unversioned_user_table_resembling_internal_name_is_protected(tmp_path):
    path = tmp_path / "lookalike.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE sqliteXrecords (name TEXT)")
        connection.execute("INSERT INTO sqliteXrecords VALUES (?)", ("keep",))
        connection.commit()
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="unversioned"):
        with ExperimentDatabase(path):
            pass
    assert path.read_bytes() == before


def test_missing_one_required_table_prevents_reopen(tmp_path):
    path = tmp_path / "missing.db"
    database = ExperimentDatabase(path)
    database.close()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE parameter_values")
    with pytest.raises(RuntimeError, match="parameter_values"):
        database.open()
    assert not database.is_open


@pytest.mark.parametrize("stage", ["ddl", "validation"])
def test_initialisation_is_atomic_even_after_version_assignment(tmp_path, monkeypatch, stage):
    path = tmp_path / "interrupted.db"
    with monkeypatch.context() as changes:
        if stage == "ddl":
            statements = experiment_database.SCHEMA_STATEMENTS[:3] + ("CREATE TABLE broken (",)
            changes.setattr(experiment_database, "SCHEMA_STATEMENTS", statements)
            error = sqlite3.OperationalError
        else:
            changes.setattr(experiment_database, "REQUIRED_TABLES", REQUIRED_TABLES + ("missing",))
            error = RuntimeError
        with pytest.raises(error):
            ExperimentDatabase(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 0
    with ExperimentDatabase(path) as database:
        assert database.schema_version == SCHEMA_VERSION
