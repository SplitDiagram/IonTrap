"""Inspect an existing experiment database without initialising or migrating it."""

import argparse
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from src.database.database_schema import REQUIRED_TABLES, SCHEMA_VERSION


@contextmanager
def read_only(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Database file not found: {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(f"Incompatible schema version {version}; expected {SCHEMA_VERSION}")
        missing = set(REQUIRED_TABLES) - set(tables(connection))
        if missing:
            raise ValueError("Missing required tables: " + ", ".join(sorted(missing)))
        yield connection


def tables(connection):
    return [row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*' ORDER BY name"
    )]


def integrity(connection):
    checks = [row[0] for row in connection.execute("PRAGMA integrity_check")]
    violations = connection.execute("PRAGMA foreign_key_check").fetchall()
    return checks, violations


def schema_report(connection):
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    lines = [f"# Experiment database schema v{version}", "",
             "The stored SQL lists column types, defaults, required fields, primary keys,",
             "checks and foreign keys. Index columns appear in lookup order.", ""]
    for table in REQUIRED_TABLES:
        sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()[0]
        lines.extend([f"## {table}", "", "```sql", sql, "```", "", "Indexes:", ""])
        for index in connection.execute("SELECT * FROM pragma_index_list(?) ORDER BY name", (table,)):
            columns = connection.execute(
                "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index["name"],)
            )
            kind = {"pk": "primary key", "u": "unique constraint", "c": "explicit"}[index["origin"]]
            lines.append(f"- {index['name']} ({kind}): " + ", ".join(row[0] for row in columns))
        lines.append("")
    return "\n".join(lines)


def timeline(connection, attempt_id):
    attempt = connection.execute(
        "SELECT * FROM attempts JOIN sessions USING(session_id) WHERE attempt_id=?", (attempt_id,)
    ).fetchone()
    if attempt is None:
        raise ValueError(f"Unknown attempt ID: {attempt_id}")
    lines = [
        f"## Attempt {attempt_id} | session {attempt['session_id']} | {attempt['mode']}", "",
        f"Started: {attempt['started_at']}. Events are ordered by sequence number.",
        "REQUESTED is an intention. REPORTED_APPLIED is a report, not independent verification.", "",
    ]
    events = connection.execute(
        "SELECT event_id, sequence_number, timestamp, phase, event_type, status, parent_event_id, "
        "before_observation_id, after_observation_id FROM events WHERE attempt_id=? ORDER BY sequence_number",
        (attempt_id,),
    )
    for event in events:
        identifier = event["event_id"]
        lines.extend([
            f"### {event['sequence_number']}. {event['event_type']} [{identifier}]",
            "", f"- {event['timestamp']} | {event['phase']} | {event['status']}",
        ])
        for key, label in (("parent_event_id", "Parent procedure"),
                           ("before_observation_id", "Before"), ("after_observation_id", "After")):
            if event[key] is not None:
                lines.append(f"- {label}: {event[key]}")
        parameters = connection.execute(
            "SELECT parameter_id, value, source, measured_at, unit, role FROM parameter_values "
            "JOIN parameter_definitions USING(parameter_id) WHERE event_id=? ORDER BY value_id", (identifier,)
        )
        for parameter in parameters:
            value = parameter["value"]
            if len(value) > 100:
                value = value[:97] + "..."
            unit = parameter["unit"] or ""
            lines.append(f"- {parameter['parameter_id']} = {value} {unit} | {parameter['role']} | "
                         f"{parameter['source']} | measured: {parameter['measured_at'] or 'not recorded'}")
        observation = connection.execute(
            "SELECT observation_id, source_id, captured_at, researcher_label, label_status, predicted_label "
            "FROM observations WHERE event_id=?", (identifier,)
        ).fetchone()
        if observation:
            lines.extend([
                f"- Observation: {observation['observation_id']} | {observation['source_id']} | "
                f"captured: {observation['captured_at']}",
                f"- Researcher: {observation['researcher_label'] or 'unlabelled'} ({observation['label_status']})"
                f" | predicted: {observation['predicted_label'] or 'not recorded'}",
            ])
        lines.append("")
    lines.append(f"Outcome: {attempt['outcome'] or 'OPEN'} | ended: {attempt['ended_at'] or 'not recorded'}")
    return "\n".join(lines)


def summary(connection, session_id=None, attempt_id=None):
    sessions = connection.execute(
        "SELECT session_id, mode, started_at FROM sessions WHERE ? IS NULL OR session_id=? "
        "ORDER BY started_at, session_id", (session_id, session_id)
    ).fetchall()
    if session_id is not None and not sessions:
        raise ValueError(f"Unknown session ID: {session_id}")
    lines = []
    selected = None
    for session in sessions:
        lines.append(f"Session {session['session_id']} | {session['mode']} | {session['started_at']}")
        attempts = connection.execute(
            "SELECT attempt_id, outcome FROM attempts WHERE session_id=? ORDER BY started_at, attempt_id",
            (session["session_id"],),
        )
        for attempt in attempts:
            identifier = attempt["attempt_id"]
            lines.append(f"  {identifier}: {attempt['outcome'] or 'OPEN'}")
            if selected is None and (attempt_id is None or identifier == attempt_id):
                selected = identifier
    if attempt_id is not None and selected is None:
        raise ValueError(f"Unknown attempt ID in selected sessions: {attempt_id}")
    if selected is not None:
        lines.extend(["", timeline(connection, selected)])
    return "\n".join(lines) or "No sessions recorded."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--session-id")
    parser.add_argument("--attempt-id", help="Defaults to the first attempt in the selection")
    parser.add_argument("--show-schema", action="store_true")
    args = parser.parse_args(argv)
    try:
        with read_only(args.database) as connection:
            print(f"Database: {args.database}")
            print("Schema version:", connection.execute("PRAGMA user_version").fetchone()[0])
            print("Tables:", ", ".join(tables(connection)))
            print("Application rows (whole database):")
            for table in REQUIRED_TABLES:
                count = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                print(f"  {table}: {count}")
            checks, violations = integrity(connection)
            print("SQLite integrity:", "; ".join(checks[:5]))
            print("Foreign keys:", f"{len(violations)} violations" if violations else "ok")
            for violation in violations[:5]:
                print(" ", dict(violation))
            if args.show_schema:
                print(schema_report(connection))
            print(summary(connection, args.session_id, args.attempt_id))
            return int(bool(violations) or checks != ["ok"])
    except sqlite3.Error as error:
        parser.exit(2, f"error: incompatible or unreadable SQLite database: {error}\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
