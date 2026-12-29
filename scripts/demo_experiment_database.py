"""Generate fictional SIMULATED records, placeholder paths and local review reports.

Run from the project root: python -m scripts.demo_experiment_database
No image files are created. All numbers and labels are invented for storage tests.
"""

import csv
import json
from pathlib import Path
import tempfile

from scripts.inspect_database import integrity, read_only, schema_report, timeline
from src.database.database_schema import REQUIRED_TABLES
from src.database.experiment_database import ExperimentDatabase


OUTPUT_DIRECTORY = Path("data/processed/diagnostics/database")
DISCLAIMER = "Synthetic example only. Fictional values, labels and placeholder paths; no equipment settings."
DEFINITIONS = [
    ("ablation_pulses", "Ablation pulse count", "count", "INTEGER", "CONFIGURATION"),
    ("waveplate_angle", "Waveplate angle", "demo units", "FLOAT", "CONTROL"),
    ("ablation_current", "Ablation current", "demo units", "FLOAT", "MEASUREMENT"),
    ("trap_drive_amp", "Trap drive amplitude", "demo units", "FLOAT", "CONFIGURATION"),
    ("fdt_amplitude", "FDT amplitude", "demo units", "FLOAT", "CONFIGURATION"),
    ("ndt_amplitude", "NDT amplitude", "demo units", "FLOAT", "CONFIGURATION"),
    ("endcap_1", "Endcap 1", "demo units", "FLOAT", "CONTROL"),
    ("endcap_2", "Endcap 2", "demo units", "FLOAT", "CONTROL"),
]


def stamp(minute):
    return f"2026-01-01T00:{minute:02d}:00+00:00"


def populate(connection):
    connection.executemany(
        "INSERT INTO sessions(session_id, operator, mode, started_at, ended_at, notes) VALUES (?,?,?,?,?,?)",
        [("S1", "Demo A", "SIMULATED", stamp(0), stamp(29), DISCLAIMER),
         ("S2", "Demo B", "SIMULATED", stamp(30), stamp(40), DISCLAIMER)],
    )
    connection.executemany(
        "INSERT INTO attempts(attempt_id, session_id, started_at, ended_at, outcome, notes) VALUES (?,?,?,?,?,?)",
        [("A1", "S1", stamp(1), stamp(15), "SUCCESS", "Fictional successful example"),
         ("A2", "S1", stamp(20), stamp(25), "FAILED", "Fictional failure"),
         ("A3", "S2", stamp(31), stamp(39), "INCOMPLETE", "Stopped without a final assessment")],
    )
    connection.executemany(
        "INSERT INTO parameter_definitions(parameter_id, display_name, unit, data_type, role) VALUES (?,?,?,?,?)",
        DEFINITIONS,
    )
    connection.executemany(
        "INSERT INTO events(event_id, attempt_id, sequence_number, timestamp, phase, event_type, status, "
        "parent_event_id) VALUES (?,?,?,?,?,?,?,?)",
        [
            ("E01", "A1", 1, stamp(2), "SETUP", "CONFIGURATION", "COMPLETED", None),
            ("E02", "A1", 2, stamp(3), "SETUP", "CAMERA_BEFORE", "COMPLETED", None),
            ("E03", "A1", 3, stamp(4), "ABLATION", "SIMULATED_ABLATION", "COMPLETED", None),
            ("E04", "A1", 4, stamp(6), "ABLATION", "CURRENT_ENTRY", "REPORTED_COMPLETED", None),
            ("E05", "A1", 5, stamp(7), "ASSESSMENT", "CAMERA_AFTER", "COMPLETED", None),
            ("E06", "A1", 6, stamp(8), "ISOLATION", "SIMULATED_ADJUSTMENT", "REPORTED_COMPLETED", None),
            ("E07", "A1", 7, stamp(9), "ISOLATION", "ANGLE_CHANGE", "REPORTED_COMPLETED", "E06"),
            ("E08", "A1", 8, stamp(9), "ISOLATION", "ENDCAP_CHANGE", "REPORTED_COMPLETED", "E06"),
            ("E09", "A1", 9, stamp(10), "ASSESSMENT", "FINAL_CAPTURE", "COMPLETED", None),
            ("E10", "A2", 1, stamp(21), "SETUP", "CONFIGURATION", "COMPLETED", None),
            ("E11", "A2", 2, stamp(22), "ABLATION", "SIMULATED_ABLATION", "FAILED", None),
            ("E12", "A3", 1, stamp(32), "SETUP", "CONFIGURATION", "COMPLETED", None),
            ("E13", "A3", 2, stamp(33), "ISOLATION", "SIMULATED_ADJUSTMENT", "UNVERIFIED", None),
        ],
    )
    values = [
        ("E01", "ablation_pulses", "15", "CONFIGURATION", None),
        ("E01", "trap_drive_amp", "12.3", "CONFIGURATION", None),
        ("E01", "fdt_amplitude", "23.4", "CONFIGURATION", None),
        ("E01", "ndt_amplitude", "34.5", "CONFIGURATION", None),
        ("E03", "ablation_pulses", "15", "SIMULATED", None),
        ("E04", "ablation_current", "4.56", "MANUAL", stamp(5)),
        ("E07", "waveplate_angle", "8.0", "REQUESTED", None),
        ("E07", "waveplate_angle", "7.9", "REPORTED_APPLIED", None),
        ("E08", "endcap_1", "1.2", "REQUESTED", None),
        ("E08", "endcap_1", "1.2", "REPORTED_APPLIED", None),
        ("E08", "endcap_2", "2.3", "REQUESTED", None),
        ("E08", "endcap_2", "2.2", "DEVICE_READBACK", stamp(9)),
        ("E10", "ablation_pulses", "10", "CONFIGURATION", None),
        ("E12", "trap_drive_amp", "11.1", "CONFIGURATION", None),
        ("E13", "waveplate_angle", "6.0", "REQUESTED", None),
    ]
    connection.executemany(
        "INSERT INTO parameter_values(value_id, event_id, parameter_id, value, source, measured_at) "
        "VALUES (?,?,?,?,?,?)",
        [(f"V{number:02d}", *value) for number, value in enumerate(values, 1)],
    )
    for identifier, owner, minute, human, status, predicted in [
        ("O1", "E02", 3, None, "UNREVIEWED", None),
        ("O2", "E05", 7, "MULTIPLE", "VISUAL_ESTIMATE", "UNCERTAIN"),
        ("O3", "E09", 10, "SINGLE", "EXPERIMENTALLY_VERIFIED", None),
    ]:
        features = [0.1, 0.02, 12, 1, 40, 40, 3.5, 2, 0.2, 2, 2.4, None, None] if predicted else None
        connection.execute(
            "INSERT INTO observations(observation_id, attempt_id, event_id, source_id, image_path, captured_at, "
            "image_shape, image_dtype, camera_metadata, roi, researcher_label, label_status, predicted_label, "
            "features, feature_version, analysis_config, quality_flags, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (identifier, "A1", owner, f"synthetic-{identifier}", f"placeholders/{identifier}.npy", stamp(minute),
             "[48, 64]", "uint16", json.dumps({"camera": "fictional"}), "[8, 8, 32, 24]",
             human, status, predicted, json.dumps(features) if features else None, "demo-v1" if features else None,
             json.dumps({"synthetic": True}) if features else None, '["placeholder_only"]', DISCLAIMER),
        )
    connection.executemany(
        "UPDATE events SET before_observation_id=?, after_observation_id=? WHERE event_id=?",
        [("O1", "O2", "E03"), ("O2", "O3", "E06")],
    )


def export_reports(connection, directory):
    checks, violations = integrity(connection)
    if checks != ["ok"] or violations:
        raise RuntimeError(f"Demo integrity failure: {checks}, {len(violations)} foreign-key violations")
    counts = []
    for table in REQUIRED_TABLES:
        order = "attempt_id, sequence_number" if table == "events" else "1"
        rows = connection.execute(f"SELECT * FROM {table} ORDER BY {order}")
        with (directory / f"{table}.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([field[0] for field in rows.description])
            writer.writerows(rows)
        count = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        counts.append(f"- {table}: {count}")
    row_counts = "\n".join(counts)
    reports = {
        "database_schema.md": schema_report(connection),
        "experiment_timeline.md": f"# Synthetic experiment timeline\n\n{DISCLAIMER}\n\n"
            "Image references are placeholders. The prediction, verification and device readback are fictional.\n\n"
            + timeline(connection, "A1"),
        "database_inspection_notes.md": f"""# Stage 1 database inspection

{DISCLAIMER} No images, classifier runs or real measurements are represented.

Reopened the committed file read-only. SQLite integrity: {checks[0]}. Foreign-key violations: {len(violations)}.
CSV files contain every column; empty fields represent missing values in this demo.

{row_counts}

## Reading the records

- Join attempts to sessions to distinguish SIMULATED from LABORATORY. Mode is required,
  but its accuracy depends on the writer. All demo sessions are SIMULATED.
- A3 is closed as INCOMPLETE; an open attempt instead has null outcome and end time.
- Use sequence_number within each attempt. E07 and E08 share a timestamp. Sequence
  numbers need not be contiguous. Measurement time may differ from event time (E04).
- REQUESTED, REPORTED_APPLIED, MANUAL and DEVICE_READBACK are distinct sources.
  Reports do not prove application. Even verification labels here are invented.
- Composite references keep parent events, observation owners and before/after links
  in one attempt. Other foreign keys prevent orphans when enabled on every writer.
  Direct self-parenting is blocked. Longer cycles and chronology need logger checks.

## Engineering review

- The unique attempt/sequence index supports ordered timelines. Session, parent,
  observation-link, label and parameter indexes support the main joins. Consider
  a time or source index only after measuring those queries against larger datasets.
- New event types and parameter definitions require no table change. The future registry
  must validate typed values stored as text. JSON, timestamps, units, nonblank IDs and
  feature schema consistency also need application validation. Enumerated roles, modes,
  statuses and labels require a schema change to expand.
- BEGIN IMMEDIATE plus individual execute calls keeps DDL, version and validation atomic.
  The transaction context rolls back on BaseException, including commit failures.
  Avoid executescript, manual commits and nested connection contexts inside it: these
  can end a transaction early. Version and table checks alone do not detect schema drift.
- The unversioned database guard uses LIKE 'sqlite_%'. Its underscore matches any
  one character, hiding names such as sqliteXrecords. Use NOT GLOB 'sqlite_*' for
  the literal internal prefix. Resolve this guard before relying on unknown files.
""",
    }
    for name, content in reports.items():
        with (directory / name).open("x", encoding="utf-8") as handle:
            handle.write(content.rstrip() + "\n")


def main():
    directory = OUTPUT_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=directory))
    path = directory / "database_demo.db"
    path.touch(exist_ok=False)
    with ExperimentDatabase(path) as database, database.transaction() as connection:
        populate(connection)
    with read_only(path) as connection:
        export_reports(connection, directory)
    print(DISCLAIMER)
    print(f"Database: {path}")
    print(f"Reports and six CSV exports: {directory}")


if __name__ == "__main__":
    main()
