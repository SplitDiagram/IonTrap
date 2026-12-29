"""Run with python -m scripts.demo_parameter_registry_database from the project root."""

import csv
from dataclasses import replace
from pathlib import Path
import tempfile

from scripts.inspect_database import integrity, read_only
from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.parameter_definition import ParameterDefinition, ParameterRole
from database.parameter_registry import ParameterRegistry


OUTPUT = Path("data/processed/diagnostics/parameters")
STAMP = "2026-01-01T00:00:00+00:00"
EXAMPLES = (
    ParameterDefinition("demo_count", "Fictional count", "INTEGER", "CONFIGURATION"),
    ParameterDefinition("demo_offset", "Fictional offset", "FLOAT", "CONTROL"),
    ParameterDefinition("demo_flag", "Fictional flag", "BOOLEAN", "CONFIGURATION"),
    ParameterDefinition("demo_text", "Fictional note", "TEXT", "CONFIGURATION"),
    ParameterDefinition("demo_reading", "Fictional reading", "FLOAT", "MEASUREMENT"),
)
VALUES = (
    ("demo_count", 17, "SIMULATED"),
    ("demo_offset", 2.75, "REQUESTED"),
    ("demo_offset", 2.5, "REPORTED_APPLIED"),
    ("demo_flag", False, "SIMULATED"),
    ("demo_text", " Δ synthetic sample ", "MANUAL"),
    ("demo_reading", -1.25e-7, "MANUAL"),
)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def rejection_examples(registry):
    lines = ["# Validation and conflicts", "",
             "Synthetic data only. Validation checks representation, not physical operating limits.", ""]
    for identifier, value, error in [
        ("demo_count", True, TypeError), ("demo_offset", "2.5", TypeError),
        ("demo_offset", float("inf"), ValueError), ("demo_flag", 1, TypeError),
        ("demo_reading", None, TypeError), ("demo_text", 7, TypeError),
    ]:
        try:
            registry.validate_value(identifier, value)
        except error as exc:
            lines.append(f"- {identifier} rejected {value!r}: {exc}")
        else:
            raise RuntimeError(f"Unexpectedly accepted {identifier} = {value!r}")

    original = registry.get("demo_offset")
    pending = ParameterDefinition("demo_pending", "Rollback probe", "TEXT", "CONTROL")
    for field, change in (("unit", "new unit"), ("role", "MEASUREMENT")):
        conflict = replace(original, **{field: change})
        try:
            if field == "unit":
                registry.register(conflict)
            else:
                registry.register_many([pending, conflict])
        except ValueError as exc:
            lines.append(f"- Changing {field} for an existing identifier was rejected: {exc}")
        else:
            raise RuntimeError("Conflicting registration accepted")
    check(not registry.contains("demo_pending") and registry.get("demo_offset") == original,
          "Conflict changed the catalogue")
    lines.extend(["", "Batch rollback passed: demo_pending is absent and demo_offset is unchanged.",
                  "An unmeasured value should be omitted, never replaced by zero."])
    return "\n".join(lines)


def write_event(database, registry):
    encoded = [
        (f"V{index}", "E1", identifier, registry.encode_value(identifier, value), source,
         STAMP if identifier == "demo_reading" else None)
        for index, (identifier, value, source) in enumerate(VALUES, 1)
    ]
    with database.transaction() as connection:
        connection.execute(
            "INSERT INTO sessions(session_id, operator, mode, started_at, notes) VALUES (?,?,?,?,?)",
            ("S1", "Fictional operator", "SIMULATED", STAMP, "Synthetic storage example only"),
        )
        connection.execute(
            "INSERT INTO attempts(attempt_id, session_id, started_at) VALUES (?,?,?)",
            ("A1", "S1", STAMP),
        )
        connection.execute(
            "INSERT INTO events(event_id, attempt_id, sequence_number, timestamp, phase, event_type, status) "
            "VALUES (?,?,?,?,?,?,?)", ("E1", "A1", 1, STAMP, "SETUP", "SYNTHETIC_DATA_ENTRY", "COMPLETED"),
        )
        connection.executemany(
            "INSERT INTO parameter_values(value_id, event_id, parameter_id, value, source, measured_at) "
            "VALUES (?,?,?,?,?,?)", encoded,
        )


def verify_conversions(database, registry):
    with database.transaction() as connection:
        rows = connection.execute(
            "SELECT parameter_id, value, source FROM parameter_values ORDER BY value_id"
        ).fetchall()
    check(len(rows) == len(VALUES), "Unexpected stored value count")
    results = []
    for row, (identifier, original, source) in zip(rows, VALUES):
        check((row["parameter_id"], row["source"]) == (identifier, source), "Incorrect value provenance")
        definition = registry.get(identifier)
        decoded = registry.decode_value(identifier, row["value"])
        check(type(decoded) is type(original) and decoded == original, f"Conversion failed: {identifier}")
        results.append((identifier, definition.data_type.value, repr(original), row["value"],
                        repr(decoded), type(decoded).__name__, "PASS", definition.role.value, source))
    return results


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def catalogue_report(definitions, initial, repeated, version, total):
    lines = [
        "# Parameter registry demonstration", "",
        "One SIMULATED session, one open attempt and one synthetic data-entry event.",
        "All stored values use fictional demo definitions. Default definitions contain no settings.", "",
        f"Default registrations: {initial} new, then {repeated} new on repeat.",
        f"Reopen verified: {len(definitions)} definitions and {total} typed values. Schema v{version} unchanged.",
        "SQLite integrity: ok. Foreign-key violations: 0. Conflicting batch rolled back.", "",
        "CONTROL describes the role of demo_offset. REQUESTED and REPORTED_APPLIED describe",
        "two distinct sources, neither an independent measurement. See value_conversion_report.csv.", "",
        "## Logger integration", "",
        "Each registry lookup starts a transaction. Resolve definitions and validate/encode values",
        "before opening the logger write transaction. Bind the encoded text to SQL parameters.",
        "Decode fetched rows after leaving the transaction. Do not nest registry lookups.", "",
    ]
    for role in ParameterRole:
        lines.extend([f"## {role.value}", "",
                      "| Origin | ID | Name | Type | Unit | Description |", "|---|---|---|---|---|---|"])
        for item in definitions:
            if item.role is role:
                origin = "Default" if item in DEFAULT_PARAMETERS else "Synthetic"
                unit = f"{item.unit} (confirmed)" if item.unit else "Unspecified"
                lines.append(f"| {origin} | {item.parameter_id} | {item.display_name} | {item.data_type.value} "
                             f"| {unit} | {item.description or '—'} |")
        lines.append("")
    return "\n".join(lines)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=OUTPUT)) if any(OUTPUT.iterdir()) else OUTPUT
    path = directory / "parameter_registry_demo.db"
    path.touch(exist_ok=False)
    with ExperimentDatabase(path) as database:
        registry = ParameterRegistry(database)
        with database.transaction() as connection:
            cookie = connection.execute("PRAGMA schema_version").fetchone()[0]
        initial = registry.register_many(DEFAULT_PARAMETERS)
        repeated = registry.register_many(DEFAULT_PARAMETERS)
        check((initial, repeated) == (8, 0), "Unexpected registration counts")
        registry.register_many(EXAMPLES)
        validation = rejection_examples(registry)
        write_event(database, registry)

    with ExperimentDatabase(path) as database:
        registry = ParameterRegistry(database)
        definitions = registry.list_parameters()
        check(set(definitions) == set(DEFAULT_PARAMETERS + EXAMPLES), "Definitions changed on reopen")
        results = verify_conversions(database, registry)
        version = database.schema_version

    with read_only(path) as connection:
        check(connection.execute("PRAGMA schema_version").fetchone()[0] == cookie, "Schema changed")
        check(integrity(connection) == (["ok"], []), "Database failed integrity checks")
        for table in ("parameter_definitions", "parameter_values"):
            rows = connection.execute(f"SELECT * FROM {table} ORDER BY 1")
            write_csv(directory / f"{table}.csv", [field[0] for field in rows.description], rows)
    write_csv(directory / "value_conversion_report.csv",
              ["parameter_id", "data_type", "original_value", "encoded_text", "decoded_value",
               "python_type", "round_trip", "role", "source"], results)
    report = catalogue_report(definitions, initial, repeated, version, len(results))
    for name, content in [("parameter_registry_report.md", report), ("parameter_validation_report.md", validation)]:
        with (directory / name).open("x", encoding="utf-8") as handle:
            handle.write(content.rstrip() + "\n")
        print(content)
    print(f"Database and reports: {path}")


if __name__ == "__main__":
    main()
