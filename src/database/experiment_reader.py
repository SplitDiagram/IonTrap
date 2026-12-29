
import json
import math
import sqlite3

from datetime import datetime

from .experiment_database import ExperimentDatabase

from .parameter_definition import (
    ParameterDefinition,
    ParameterRole,
)

from .experiment_records import (
    SessionMode,
    AttemptOutcome,
    ExperimentPhase,
    EventStatus,
    ParameterSource,
    SessionRecord,
    AttemptRecord,
    EventRecord,
    ParameterValueRecord,
    TimelineEntry,
)


class ExperimentReader:
    """
    Retrieves structured experiment history from SQLite.

    Responsibilities:
        - Retrieve sessions and attempts.
        - Reconstruct ordered experiment timelines.
        - Decode recorded parameter values.
        - Retrieve latest reported settings and measurements.

    Does not modify experimental records.
    """

    def __init__(
        self,
        database: ExperimentDatabase,
    ) -> None:

        if not isinstance(database, ExperimentDatabase):
            raise TypeError(
                "database must be an ExperimentDatabase"
            )

        if not database.is_open:
            raise RuntimeError("Database must be open")

        self._database = database

    # --------------------------------------------------
    # Sessions
    # --------------------------------------------------

    def get_session(
        self,
        session_id: str,
    ) -> SessionRecord:
        """Retrieve one session."""

        with self._database.transaction() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()

        if row is None:
            raise KeyError(
                f"Unknown session: {session_id}"
            )

        return self._session_from_row(row)

    def list_sessions(self) -> list[SessionRecord]:
        """Return sessions, most recent first."""

        with self._database.transaction() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM sessions
                ORDER BY started_at DESC, session_id
                """
            ).fetchall()

        return [
            self._session_from_row(row)
            for row in rows
        ]

    # --------------------------------------------------
    # Attempts
    # --------------------------------------------------

    def get_attempt(
        self,
        attempt_id: str,
    ) -> AttemptRecord:
        """Retrieve one attempt."""

        with self._database.transaction() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM attempts
                WHERE attempt_id = ?
                """,
                (attempt_id,),
            ).fetchone()

        if row is None:
            raise KeyError(
                f"Unknown attempt: {attempt_id}"
            )

        return self._attempt_from_row(row)

    def list_attempts(
        self,
        session_id: str,
    ) -> list[AttemptRecord]:
        """Return all attempts in a session."""

        with self._database.transaction() as connection:

            session = connection.execute(
                """
                SELECT 1
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()

            if session is None:
                raise KeyError(
                    f"Unknown session: {session_id}"
                )

            rows = connection.execute(
                """
                SELECT *
                FROM attempts
                WHERE session_id = ?
                ORDER BY started_at, attempt_id
                """,
                (session_id,),
            ).fetchall()

        return [
            self._attempt_from_row(row)
            for row in rows
        ]

    # --------------------------------------------------
    # Experiment timelines
    # --------------------------------------------------

    def get_attempt_timeline(
        self,
        attempt_id: str,
    ) -> list[TimelineEntry]:
        """
        Retrieve all events and associated parameter values.

        Events are ordered by sequence number, not timestamps.

        Both queries use the same transaction so that the
        returned timeline represents a consistent snapshot.
        """

        with self._database.transaction() as connection:

            attempt = connection.execute(
                """
                SELECT 1
                FROM attempts
                WHERE attempt_id = ?
                """,
                (attempt_id,),
            ).fetchone()

            if attempt is None:
                raise KeyError(
                    f"Unknown attempt: {attempt_id}"
                )

            event_rows = connection.execute(
                """
                SELECT *
                FROM events
                WHERE attempt_id = ?
                ORDER BY sequence_number
                """,
                (attempt_id,),
            ).fetchall()

            parameter_rows = connection.execute(
                """
                SELECT
                    pv.*,
                    pd.display_name,
                    pd.unit,
                    pd.data_type,
                    pd.role,
                    pd.description,
                    e.timestamp AS recorded_at
                FROM parameter_values AS pv
                JOIN parameter_definitions AS pd
                    ON pd.parameter_id = pv.parameter_id
                JOIN events AS e
                    ON e.event_id = pv.event_id
                WHERE e.attempt_id = ?
                ORDER BY
                    e.sequence_number,
                    pv.parameter_id,
                    pv.source,
                    pv.value_id
                """,
                (attempt_id,),
            ).fetchall()

        # Group parameter values by their parent event.
        parameters_by_event = {}

        for row in parameter_rows:

            parameter = self._parameter_from_row(row)

            parameters_by_event.setdefault(
                parameter.event_id,
                [],
            ).append(parameter)

        # Construct one structured entry for every event.
        timeline = []

        for row in event_rows:

            event = self._event_from_row(row)

            timeline.append(
                TimelineEntry(
                    event=event,
                    parameters=tuple(
                        parameters_by_event.get(
                            event.event_id,
                            [],
                        )
                    ),
                )
            )

        return timeline

    # --------------------------------------------------
    # Parameter history
    # --------------------------------------------------

    def get_parameter_history(
        self,
        attempt_id: str,
        parameter_id: str | None = None,
    ) -> list[ParameterValueRecord]:
        """
        Retrieve parameter history for an attempt.

        Optionally restrict results to one parameter.
        """

        history = []

        for entry in self.get_attempt_timeline(attempt_id):

            for parameter in entry.parameters:

                if (
                    parameter_id is None
                    or parameter.parameter_id == parameter_id
                ):
                    history.append(parameter)

        return history

    def get_latest_known_parameters(
        self,
        attempt_id: str,
    ) -> dict[str, ParameterValueRecord]:
        """
        Retrieve latest reported controls and configuration.

        Requested values do not replace reported values.

        These are historical records, NOT guaranteed live
        hardware state.
        """

        eligible_sources = {
            ParameterSource.MANUAL,
            ParameterSource.REPORTED_APPLIED,
            ParameterSource.DEVICE_READBACK,
            ParameterSource.SIMULATED,
        }

        def eligible(record):

            if record.role == ParameterRole.MEASUREMENT:
                return False

            if record.source in eligible_sources:
                return True

            return (
                record.role == ParameterRole.CONFIGURATION
                and record.source == ParameterSource.CONFIGURATION
            )

        return self._latest_parameters(
            attempt_id,
            eligible,
        )

    def get_latest_requested_parameters(
        self,
        attempt_id: str,
    ) -> dict[str, ParameterValueRecord]:
        """Retrieve requested settings separately."""

        return self._latest_parameters(
            attempt_id,
            lambda record: (
                record.source == ParameterSource.REQUESTED
            ),
        )

    def get_latest_measurements(
        self,
        attempt_id: str,
    ) -> dict[str, ParameterValueRecord]:
        """
        Retrieve the latest recorded measurements.

        Measurements describe particular observations,
        not necessarily the present experimental state.
        """

        return self._latest_parameters(
            attempt_id,
            lambda record: (
                record.role == ParameterRole.MEASUREMENT
                and record.source in {
                    ParameterSource.MANUAL,
                    ParameterSource.DEVICE_READBACK,
                    ParameterSource.IMPORTED,
                    ParameterSource.SIMULATED,
                }
            ),
        )

    def _latest_parameters(
        self,
        attempt_id: str,
        predicate,
    ) -> dict[str, ParameterValueRecord]:
        """
        Select the most recent eligible record per parameter.

        Measurement time is preferred when available.
        Sequence number resolves equal timestamps.

        For equally timed records within one event,
        device readback is preferred over manual reports.
        """

        latest = {}
        latest_keys = {}

        source_priority = {
            ParameterSource.IMPORTED: 0,
            ParameterSource.CONFIGURATION: 1,
            ParameterSource.SIMULATED: 2,
            ParameterSource.REQUESTED: 3,
            ParameterSource.MANUAL: 4,
            ParameterSource.REPORTED_APPLIED: 5,
            ParameterSource.DEVICE_READBACK: 6,
        }

        for entry in self.get_attempt_timeline(attempt_id):

            for record in entry.parameters:

                if not predicate(record):
                    continue

                key = (
                    record.effective_at,
                    entry.event.sequence_number,
                    source_priority[record.source],
                    record.value_id,
                )

                previous_key = latest_keys.get(
                    record.parameter_id
                )

                if previous_key is None or key > previous_key:

                    latest[record.parameter_id] = record

                    latest_keys[record.parameter_id] = key

        return dict(sorted(latest.items()))

    # --------------------------------------------------
    # Database row conversion
    # --------------------------------------------------

    @staticmethod
    def _parse_timestamp(
        value: str,
    ) -> datetime:

        timestamp = datetime.fromisoformat(value)

        if timestamp.utcoffset() is None:
            raise ValueError(
                "Stored timestamp must be timezone-aware"
            )

        return timestamp

    @classmethod
    def _optional_timestamp(
        cls,
        value: str | None,
    ) -> datetime | None:

        if value is None:
            return None

        return cls._parse_timestamp(value)

    @classmethod
    def _session_from_row(
        cls,
        row: sqlite3.Row,
    ) -> SessionRecord:

        return SessionRecord(
            session_id=row["session_id"],
            operator=row["operator"],
            mode=SessionMode(row["mode"]),
            started_at=cls._parse_timestamp(
                row["started_at"]
            ),
            ended_at=cls._optional_timestamp(
                row["ended_at"]
            ),
            notes=row["notes"],
        )

    @classmethod
    def _attempt_from_row(
        cls,
        row: sqlite3.Row,
    ) -> AttemptRecord:

        outcome = (
            AttemptOutcome(row["outcome"])
            if row["outcome"] is not None
            else None
        )

        return AttemptRecord(
            attempt_id=row["attempt_id"],
            session_id=row["session_id"],
            started_at=cls._parse_timestamp(
                row["started_at"]
            ),
            ended_at=cls._optional_timestamp(
                row["ended_at"]
            ),
            outcome=outcome,
            notes=row["notes"],
        )

    @classmethod
    def _event_from_row(
        cls,
        row: sqlite3.Row,
    ) -> EventRecord:

        def reject_constant(value):
            """Reject non-standard JSON numerical constants."""
            raise ValueError(
                f"Invalid JSON constant: {value}"
            )

        def parse_finite_float(value: str) -> float:
            """Reject numbers outside the finite float range."""
            result = float(value)
            if not math.isfinite(result):
                raise ValueError(
                    f"JSON number exceeds finite float range: {value}"
                )
            return result

        details = json.loads(
            row["details"],
            parse_constant=reject_constant,
            parse_float=parse_finite_float,
        )

        if not isinstance(details, dict):
            raise ValueError(
                "Stored event details must be a JSON object"
            )

        return EventRecord(
            event_id=row["event_id"],
            attempt_id=row["attempt_id"],
            sequence_number=row["sequence_number"],
            timestamp=cls._parse_timestamp(
                row["timestamp"]
            ),
            phase=ExperimentPhase(row["phase"]),
            event_type=row["event_type"],
            status=EventStatus(row["status"]),
            details=details,
            parent_event_id=row["parent_event_id"],
            before_observation_id=row["before_observation_id"],
            after_observation_id=row["after_observation_id"],
        )

    @classmethod
    def _parameter_from_row(
        cls,
        row: sqlite3.Row,
    ) -> ParameterValueRecord:

        definition = ParameterDefinition(
            parameter_id=row["parameter_id"],
            display_name=row["display_name"],
            data_type=row["data_type"],
            role=row["role"],
            unit=row["unit"],
            description=row["description"],
        )

        decoded = definition.decode_value(
            row["value"]
        )

        return ParameterValueRecord(
            value_id=row["value_id"],
            event_id=row["event_id"],
            parameter_id=definition.parameter_id,
            display_name=definition.display_name,
            unit=definition.unit,
            role=definition.role,
            value=decoded,
            source=ParameterSource(row["source"]),
            recorded_at=cls._parse_timestamp(
                row["recorded_at"]
            ),
            measured_at=cls._optional_timestamp(
                row["measured_at"]
            ),
        )
