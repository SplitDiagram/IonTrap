"""Generate and inspect an isolated, fictional Stage 3 history from the project root."""

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import mkdtemp

from scripts.inspect_database import integrity, read_only
from src.database.database_schema import REQUIRED_TABLES
from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.experiment_records import ParameterEntry
from src.database.parameter_definition import ParameterDefinition
from src.database.parameter_registry import ParameterRegistry


ROOT = Path("data/processed/diagnostics/experiment_logging")
CURRENT = "ablation_current"
DEMO = (
    ParameterDefinition("demo_step", "Fictional position", "INTEGER", "CONTROL", "ticks"),
    ParameterDefinition("demo_profile", "Fictional profile", "TEXT", "CONFIGURATION"),
)
SCENARIOS = [
    ("SUCCESS", "Compare two fictional adjustments", "Synthetic target accepted"),
    ("FAILED", "Exercise a failed adjustment", "Synthetic adjustment failed"),
    ("INCOMPLETE", "Review a pending request", "Review ended before completion"),
]


def record_attempt(logger, session, outcome, initial, final):
    attempt = logger.start_attempt(session, notes=initial)
    logger.record_parameters(attempt, "SETUP", [
        ParameterEntry("demo_profile", "fictional", "CONFIGURATION"),
        ParameterEntry("demo_step", 0, "SIMULATED"),
    ], details={"initial_notes": initial})
    loading = logger.record_event(attempt, "ABLATION", "SIMULATED_LOADING", "COMPLETED")
    observed = datetime.now(timezone.utc) - timedelta(minutes=1)
    for value, when in [(1.25, observed), (0.75, observed - timedelta(minutes=1))]:
        logger.record_measurement(attempt, "ABLATION", CURRENT, value, "MANUAL",
                                  measured_at=when, parent_event_id=loading,
                                  details={"note": "Fictional reading"})
    for number in (1, 2):
        parent = logger.record_event(attempt, "ISOLATION", "DEMO_PROCEDURE", "APPROVED",
                                     details={"procedure": number})
        logger.record_event(
            attempt, "ISOLATION", "ADJUSTMENT", "REQUESTED", parent_event_id=parent,
            parameters=[ParameterEntry("demo_step", number * 10, "REQUESTED")],
        )
        if number == 1:
            logger.record_event(
                attempt, "ISOLATION", "ADJUSTMENT", "REPORTED_COMPLETED", parent_event_id=parent,
                parameters=[ParameterEntry("demo_step", 9, "REPORTED_APPLIED")],
            )
        elif outcome != "INCOMPLETE":
            status = "FAILED" if outcome == "FAILED" else "REJECTED"
            logger.record_event(attempt, "ISOLATION", "ADJUSTMENT", status, parent_event_id=parent)
    logger.end_attempt(attempt, outcome, notes=final)
    try:
        logger.record_event(attempt, "ASSESSMENT", "LATE_EVENT", "COMPLETED")
    except RuntimeError as error:
        if "Attempt is closed" not in str(error):
            raise
    else:
        raise RuntimeError("Closed attempt accepted an operational event")


def populate(database):
    ParameterRegistry(database).register_many((*DEFAULT_PARAMETERS, *DEMO))
    logger = ExperimentLogger(database)
    for operator, scenarios in [("Demo A", SCENARIOS[:2]), ("Demo B", SCENARIOS[2:])]:
        session = logger.start_session(operator, "SIMULATED", notes="Synthetic records only")
        for scenario in scenarios:
            record_attempt(logger, session, *scenario)
        logger.end_session(session)


def snapshot(database):
    reader = ExperimentReader(database)
    sessions = reader.list_sessions()
    attempts = [attempt for session in sessions for attempt in reader.list_attempts(session.session_id)]
    timelines = {attempt.attempt_id: reader.get_attempt_timeline(attempt.attempt_id)
                 for attempt in attempts}
    return sessions, attempts, timelines, ParameterRegistry(database).list_parameters()


def time_text(value):
    return value.isoformat() if value else ""


def parameter_row(attempt, event, item):
    return {
        "session_id": attempt.session_id, "attempt_id": attempt.attempt_id,
        "event_id": item.event_id, "sequence_number": event.sequence_number,
        "event_status": event.status.value, "value_id": item.value_id,
        "parameter_id": item.parameter_id, "display_name": item.display_name,
        "value": item.value, "python_type": type(item.value).__name__,
        "unit": item.unit, "role": item.role.value, "source": item.source.value,
        "recorded_at": time_text(item.recorded_at), "measured_at": time_text(item.measured_at),
        "effective_at": time_text(item.effective_at),
    }


def export_history(folder, reader, attempts, timelines):
    lines = ["# Synthetic timelines", "", "All sessions are SIMULATED. Times are UTC."]
    reports = {name: [] for name in (
        "parameter_history", "latest_known_parameters", "latest_requested_parameters",
        "latest_measurements",
    )}
    for attempt in attempts:
        key = attempt.attempt_id
        timeline = timelines[key]
        events = {entry.event.event_id: entry.event for entry in timeline}
        lines.extend(["", f"## {attempt.outcome.value} · Attempt `{key}`",
                      "", f"Session `{attempt.session_id}`", ""])
        for number, entry in enumerate(timeline, 1):
            event = entry.event
            if event.sequence_number != number or event.event_type == "LATE_EVENT":
                raise ValueError("Invalid attempt history")
            lines.extend([
                f"### {number}. {event.event_type} · {event.phase.value} · {event.status.value}",
                "", f"{event.timestamp.isoformat()} · Event `{event.event_id}`", "",
            ])
            if event.parent_event_id:
                parent = events[event.parent_event_id]
                lines.extend([f"Part of #{parent.sequence_number} {parent.event_type}", ""])
            if event.details:
                lines.extend([f"Details `{json.dumps(event.details, ensure_ascii=False)}`", ""])
            for item in entry.parameters:
                unit = f" {item.unit}" if item.unit else ""
                measured = time_text(item.measured_at) or "unspecified"
                lines.append(f"- {item.display_name} (`{item.parameter_id}`) = {item.value}{unit} "
                             f"· {item.source.value} · measured {measured} "
                             f"· recorded {time_text(item.recorded_at)}")
                reports["parameter_history"].append(parameter_row(attempt, event, item))
            lines.append("")
        lines.extend([f"**Outcome** {attempt.outcome.value} — {attempt.notes}", ""])
        known = reader.get_latest_known_parameters(key)
        requested = reader.get_latest_requested_parameters(key)
        measurements = reader.get_latest_measurements(key)
        if (set(known) != {"demo_profile", "demo_step"} or known["demo_step"].value != 9
                or requested["demo_step"].value != 20 or set(measurements) != {CURRENT}
                or measurements[CURRENT].value != 1.25):
            raise ValueError("Unexpected latest values")
        for name, values in [("latest_known_parameters", known),
                             ("latest_requested_parameters", requested),
                             ("latest_measurements", measurements)]:
            for item in values.values():
                reports[name].append(parameter_row(attempt, events[item.event_id], item))

    (folder / "experiment_timelines.md").write_text("\n".join(lines), encoding="utf-8")
    for name, rows in reports.items():
        with (folder / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


REVIEW = """# Stage 3 engineering review

## Defects reproduced in the focused tests

- When final notes replace the attempt row, the starting event has no copy of the initial notes.
  Encode the supplied notes in ATTEMPT_STARTED details using the existing strict encoder.
  This demo duplicates them in the initial snapshot so the original text remains visible.
- External JSON such as {"x":[1e999]} decodes to infinity. The existing parse_constant hook
  only handles explicit special tokens. Supply a parse_float callback that checks
  math.isfinite after conversion and raises ValueError on overflow.

## Transaction and history findings

Registry lookups and value encoding precede the event write transaction. Injected failures
during opening, closing and the second parameter insert rolled back all related changes.
Sequence allocation within the write transaction preserves order on timestamp ties and
after rollback. Parent event IDs group multiple procedures within each attempt.

Typed values survive decoding. Manual entries, requests, reports and observations retain
their sources. Latest selection uses effective time, then event sequence, then source
priority. A report can be stale. Event status is not a filter for latest values, so
callers should avoid attaching applied values to failed requests without evidence.
A completed recording is no guarantee of live state. Session mode and value source are
separate. LABORATORY sessions reject SIMULATED values, but provenance relies on callers.

## Integration and refinements

The controller can retain session, attempt and parent IDs. A GUI can present timelines
and separate requested, reported and measured views with timestamps. Keep database
work off the interactive path if histories become large. Each reader snapshot uses
BEGIN IMMEDIATE, reserving a writer slot even though the reader changes no rows.
Separate calls can observe different snapshots. Each latest query rebuilds the entire
timeline. Measurement logging looks up the definition twice. Profile before optimising.
Malformed timestamps, unknown enum values, malformed JSON and invalid typed values
raise errors. Including the offending event or value ID would aid diagnosis.

## Out of scope

No raw image storage, public observation creation, automatic label verification,
hardware safety enforcement, guaranteed live state, concurrent operator coordination,
schema migrations or machine-learning dataset export. Observation labels are outside
the reader API. Test observations are relationship placeholders only.
"""


def main():
    try:
        ROOT.mkdir(parents=True)
        folder = ROOT
    except FileExistsError:
        folder = Path(mkdtemp(prefix="run_", dir=ROOT))
    path = folder / "experiment_logging_demo.db"
    path.touch(exist_ok=False)
    with ExperimentDatabase(path) as database:
        populate(database)
        original = snapshot(database)
    with ExperimentDatabase(path) as database:
        recovered = snapshot(database)
        if recovered != original:
            raise ValueError("Reopened history differs from the original")
        sessions, attempts, timelines, definitions = recovered
        export_history(folder, ExperimentReader(database), attempts, timelines)

    with read_only(path) as connection:
        checks, violations = integrity(connection)
        counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in REQUIRED_TABLES}
    if checks != ["ok"] or violations:
        raise ValueError(f"Integrity failure {checks}, foreign-key errors {violations}")
    if (len(sessions) != 2 or len(attempts) != 3 or len(definitions) != len(DEFAULT_PARAMETERS) + len(DEMO)
            or counts["events"] != sum(map(len, timelines.values()))
            or counts["parameter_values"] != sum(len(entry.parameters)
                                                 for timeline in timelines.values() for entry in timeline)):
        raise ValueError("Unexpected history size")
    lines = [
        "# Experiment logging demonstration", "",
        "Two fictional SIMULATED sessions. No hardware operations or images.", "",
        "| Table | Rows |", "|---|---:|",
        *[f"| {table} | {count} |" for table, count in counts.items()], "",
        "| Outcome | Attempt | Events | Final note |", "|---|---|---:|---|",
        *[f"| {item.outcome.value} | {item.attempt_id} | {len(timelines[item.attempt_id])} | {item.notes} |"
          for item in attempts], "",
        "All attempts are closed, including the one assessed as INCOMPLETE.",
        "All rejected late writes left their histories intact. Each attempt has two procedures.",
        "The last report remains 9 fictional ticks despite a request for 20.",
        "The newer fictional 1.25 nA reading takes precedence over the later entry of 0.75 nA.", "",
        "Sessions, attempts, definitions, events and values matched after reopening.",
        "SQLite integrity passed with zero foreign-key violations.", "",
        "See [timelines](experiment_timelines.md) and [engineering review](experiment_logging_review.md).",
    ]
    report = "\n".join(lines) + "\n"
    (folder / "experiment_logging_report.md").write_text(report, encoding="utf-8")
    (folder / "experiment_logging_review.md").write_text(REVIEW, encoding="utf-8")
    print(report)
    print(f"Outputs in {folder}")


if __name__ == "__main__":
    main()
