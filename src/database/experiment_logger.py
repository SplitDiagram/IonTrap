
import json
import sqlite3

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from .experiment_database import ExperimentDatabase
from .parameter_registry import ParameterRegistry

from .parameter_definition import (
    ParameterRole,
    ParameterValue,
)

from .experiment_records import (
    SessionMode,
    AttemptOutcome,
    ExperimentPhase,
    EventStatus,
    ParameterSource,
    ParameterEntry,
)


class ExperimentLogger:
    """
    Persists experiment sessions, attempts, events and parameters.

    All database writes are transactional.

    This class records experimental history but does not
    execute hardware operations or determine ion states.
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
        self._registry = ParameterRegistry(database)

    # --------------------------------------------------
    # Session management
    # --------------------------------------------------

    def start_session(
        self,
        operator: str,
        mode: SessionMode,
        notes: str | None = None,
    ) -> str:
        """Create a new experiment session."""

        self._validate_text("operator", operator)
        self._validate_optional_text("notes", notes)

        mode = SessionMode(mode)

        session_id = self._new_id()
        timestamp = self._utc_now()

        with self._database.transaction() as connection:

            connection.execute(
                """
                INSERT INTO sessions (
                    session_id,
                    operator,
                    mode,
                    started_at,
                    notes
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    operator.strip(),
                    mode.value,
                    timestamp,
                    notes,
                ),
            )

        return session_id

    def end_session(
        self,
        session_id: str,
    ) -> None:
        """
        Close a session.

        All attempts belonging to it must first be ended.
        """

        self._validate_text("session_id", session_id)

        with self._database.transaction() as connection:

            self._require_active_session(
                connection,
                session_id,
            )

            active_attempt = connection.execute(
                """
                SELECT attempt_id
                FROM attempts
                WHERE session_id = ?
                  AND ended_at IS NULL
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()

            if active_attempt is not None:
                raise RuntimeError(
                    "Cannot end a session with an active attempt"
                )

            connection.execute(
                """
                UPDATE sessions
                SET ended_at = ?
                WHERE session_id = ?
                """,
                (
                    self._utc_now(),
                    session_id,
                ),
            )

    # --------------------------------------------------
    # Attempt management
    # --------------------------------------------------

    def start_attempt(
        self,
        session_id: str,
        notes: str | None = None,
    ) -> str:
        """
        Start a new trapping attempt.

        V1 permits one active attempt per session.
        """

        self._validate_text("session_id", session_id)
        self._validate_optional_text("notes", notes)

        attempt_id = self._new_id()

        with self._database.transaction() as connection:

            self._require_active_session(
                connection,
                session_id,
            )

            active_attempt = connection.execute(
                """
                SELECT attempt_id
                FROM attempts
                WHERE session_id = ?
                  AND ended_at IS NULL
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()

            if active_attempt is not None:
                raise RuntimeError(
                    "Session already has an active attempt"
                )

            timestamp = self._utc_now()

            connection.execute(
                """
                INSERT INTO attempts (
                    attempt_id,
                    session_id,
                    started_at,
                    notes
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    session_id,
                    timestamp,
                    notes,
                ),
            )

            # Record the beginning of the timeline.
            self._insert_event(
                connection=connection,
                attempt_id=attempt_id,
                phase=ExperimentPhase.SETUP,
                event_type="ATTEMPT_STARTED",
                status=EventStatus.COMPLETED,
                details_json=self._encode_details({
                    "notes": notes,
                }),
                timestamp=timestamp,
            )

        return attempt_id

    def end_attempt(
        self,
        attempt_id: str,
        outcome: AttemptOutcome,
        notes: str | None = None,
    ) -> None:
        """
        Finish an attempt with an operator-assessed outcome.

        The database records the assessment; it does not
        independently verify experimental success.
        """

        self._validate_text("attempt_id", attempt_id)
        self._validate_optional_text("notes", notes)

        outcome = AttemptOutcome(outcome)

        details_json = self._encode_details({
            "outcome": outcome.value,
            "notes": notes,
        })

        with self._database.transaction() as connection:

            self._require_active_attempt(
                connection,
                attempt_id,
            )

            timestamp = self._utc_now()

            self._insert_event(
                connection=connection,
                attempt_id=attempt_id,
                phase=ExperimentPhase.ASSESSMENT,
                event_type="ATTEMPT_ENDED",
                status=EventStatus.COMPLETED,
                details_json=details_json,
                timestamp=timestamp,
            )

            connection.execute(
                """
                UPDATE attempts
                SET ended_at = ?,
                    outcome = ?,
                    notes = COALESCE(?, notes)
                WHERE attempt_id = ?
                """,
                (
                    timestamp,
                    outcome.value,
                    notes,
                    attempt_id,
                ),
            )

    # --------------------------------------------------
    # Event recording
    # --------------------------------------------------

    def record_event(
        self,
        attempt_id: str,
        phase: ExperimentPhase,
        event_type: str,
        status: EventStatus,
        *,
        details: dict[str, Any] | None = None,
        parameters: Iterable[ParameterEntry] = (),
        parent_event_id: str | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
    ) -> str:
        """
        Record one event and its associated parameters.

        Everything is inserted in one transaction.

        Related events can be grouped using parent_event_id.
        Observation links may be supplied when those
        observations already exist in the same attempt.
        """

        self._validate_text("attempt_id", attempt_id)
        self._validate_text("event_type", event_type)

        self._validate_optional_text(
            "parent_event_id",
            parent_event_id,
        )

        self._validate_optional_text(
            "before_observation_id",
            before_observation_id,
        )

        self._validate_optional_text(
            "after_observation_id",
            after_observation_id,
        )

        phase = ExperimentPhase(phase)
        status = EventStatus(status)

        event_type = event_type.strip()

        # Lifecycle events are owned by start/end_attempt.
        if event_type.upper() in (
            "ATTEMPT_STARTED",
            "ATTEMPT_ENDED",
        ):
            raise ValueError(
                "Use the dedicated attempt lifecycle methods"
            )

        details_json = self._encode_details(details)

        # Registry operations have their own transactions.
        # Validate and encode BEFORE the event transaction.
        encoded_parameters = self._prepare_parameters(
            parameters
        )

        with self._database.transaction() as connection:

            attempt = self._require_active_attempt(
                connection,
                attempt_id,
            )

            if attempt["session_mode"] == "LABORATORY":

                if any(
                    source == ParameterSource.SIMULATED.value
                    for _, _, source, _ in encoded_parameters
                ):
                    raise ValueError(
                        "Simulated values cannot be recorded "
                        "in a laboratory session"
                    )

            event_id = self._insert_event(
                connection=connection,
                attempt_id=attempt_id,
                phase=phase,
                event_type=event_type,
                status=status,
                details_json=details_json,
                timestamp=self._utc_now(),
                parent_event_id=parent_event_id,
                before_observation_id=before_observation_id,
                after_observation_id=after_observation_id,
            )

            for (
                parameter_id,
                encoded_value,
                source,
                measured_at,
            ) in encoded_parameters:

                connection.execute(
                    """
                    INSERT INTO parameter_values (
                        value_id,
                        event_id,
                        parameter_id,
                        value,
                        source,
                        measured_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self._new_id(),
                        event_id,
                        parameter_id,
                        encoded_value,
                        source,
                        measured_at,
                    ),
                )

        return event_id

    def record_parameters(
        self,
        attempt_id: str,
        phase: ExperimentPhase,
        parameters: Iterable[ParameterEntry],
        *,
        details: dict[str, Any] | None = None,
        parent_event_id: str | None = None,
    ) -> str:
        """
        Record a snapshot or group of experimental settings.

        COMPLETED means the recording operation completed,
        not that physical settings were verified.
        """

        parameters = tuple(parameters)

        if not parameters:
            raise ValueError(
                "At least one parameter must be supplied"
            )

        return self.record_event(
            attempt_id=attempt_id,
            phase=phase,
            event_type="PARAMETERS_RECORDED",
            status=EventStatus.COMPLETED,
            details=details,
            parameters=parameters,
            parent_event_id=parent_event_id,
        )

    def record_measurement(
        self,
        attempt_id: str,
        phase: ExperimentPhase,
        parameter_id: str,
        value: ParameterValue,
        source: ParameterSource = ParameterSource.MANUAL,
        *,
        measured_at: datetime | None = None,
        details: dict[str, Any] | None = None,
        parent_event_id: str | None = None,
    ) -> str:
        """Record one registered measurement."""

        definition = self._registry.get(parameter_id)

        if definition.role != ParameterRole.MEASUREMENT:
            raise ValueError(
                f"'{parameter_id}' is not a measurement parameter"
            )

        return self.record_event(
            attempt_id=attempt_id,
            phase=phase,
            event_type="MEASUREMENT_RECORDED",
            status=EventStatus.COMPLETED,
            details=details,
            parameters=(
                ParameterEntry(
                    parameter_id=parameter_id,
                    value=value,
                    source=source,
                    measured_at=measured_at,
                ),
            ),
            parent_event_id=parent_event_id,
        )

    # --------------------------------------------------
    # Internal event and parameter handling
    # --------------------------------------------------

    def _insert_event(
        self,
        connection: sqlite3.Connection,
        attempt_id: str,
        phase: ExperimentPhase,
        event_type: str,
        status: EventStatus,
        details_json: str,
        timestamp: str,
        parent_event_id: str | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
    ) -> str:
        """
        Insert an event using an existing transaction.

        Sequence numbers are allocated while the write
        transaction is active.
        """

        row = connection.execute(
            """
            SELECT COALESCE(MAX(sequence_number), 0) + 1
                AS next_sequence
            FROM events
            WHERE attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()

        sequence_number = int(row["next_sequence"])

        event_id = self._new_id()

        connection.execute(
            """
            INSERT INTO events (
                event_id,
                attempt_id,
                sequence_number,
                timestamp,
                phase,
                event_type,
                status,
                details,
                parent_event_id,
                before_observation_id,
                after_observation_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                attempt_id,
                sequence_number,
                timestamp,
                phase.value,
                event_type,
                status.value,
                details_json,
                parent_event_id,
                before_observation_id,
                after_observation_id,
            ),
        )

        return event_id

    def _prepare_parameters(
        self,
        parameters: Iterable[ParameterEntry],
    ) -> list[tuple[str, str, str, str | None]]:
        """
        Validate and encode parameters before writing.

        V1 allows one value for each parameter/source pair
        within an event. Further readings become new events.
        """

        encoded = []
        seen = set()

        for entry in parameters:

            if not isinstance(entry, ParameterEntry):
                raise TypeError(
                    "parameters must contain ParameterEntry objects"
                )

            source = ParameterSource(entry.source)

            definition = self._registry.get(
                entry.parameter_id
            )

            if definition.role == ParameterRole.MEASUREMENT:

                if source in (
                    ParameterSource.REQUESTED,
                    ParameterSource.REPORTED_APPLIED,
                    ParameterSource.CONFIGURATION,
                ):
                    raise ValueError(
                        "Measurements require an observational "
                        "or imported data source"
                    )

            key = (entry.parameter_id, source)

            if key in seen:
                raise ValueError(
                    "Duplicate parameter/source pair "
                    f"in event: {entry.parameter_id}"
                )

            seen.add(key)

            encoded_value = definition.encode_value(
                entry.value
            )

            measured_at = None

            if entry.measured_at is not None:

                measured_at = self._encode_timestamp(
                    entry.measured_at
                )

            encoded.append((
                entry.parameter_id,
                encoded_value,
                source.value,
                measured_at,
            ))

        return encoded

    # --------------------------------------------------
    # Database state validation
    # --------------------------------------------------

    @staticmethod
    def _require_active_session(
        connection: sqlite3.Connection,
        session_id: str,
    ) -> sqlite3.Row:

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

        if row["ended_at"] is not None:
            raise RuntimeError(
                f"Session is closed: {session_id}"
            )

        return row

    @staticmethod
    def _require_active_attempt(
        connection: sqlite3.Connection,
        attempt_id: str,
    ) -> sqlite3.Row:

        row = connection.execute(
            """
            SELECT
                attempts.*,
                sessions.mode AS session_mode,
                sessions.ended_at AS session_ended_at
            FROM attempts
            JOIN sessions
                ON sessions.session_id = attempts.session_id
            WHERE attempts.attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()

        if row is None:
            raise KeyError(
                f"Unknown attempt: {attempt_id}"
            )

        if row["ended_at"] is not None:
            raise RuntimeError(
                f"Attempt is closed: {attempt_id}"
            )

        if row["session_ended_at"] is not None:
            raise RuntimeError(
                "Parent session is closed"
            )

        return row

    # --------------------------------------------------
    # General helpers
    # --------------------------------------------------

    @staticmethod
    def _new_id() -> str:
        """Generate a unique database identifier."""
        return uuid4().hex

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat(
            timespec="microseconds"
        )

    @staticmethod
    def _encode_timestamp(value: datetime) -> str:

        if not isinstance(value, datetime):
            raise TypeError(
                "Timestamp must be a datetime"
            )

        if value.utcoffset() is None:
            raise ValueError(
                "Timestamp must be timezone-aware"
            )

        return value.astimezone(
            timezone.utc
        ).isoformat(timespec="microseconds")

    @staticmethod
    def _validate_text(
        name: str,
        value: str,
    ) -> None:

        if not isinstance(value, str):
            raise TypeError(
                f"{name} must be a string"
            )

        if not value.strip():
            raise ValueError(
                f"{name} cannot be empty"
            )

    @staticmethod
    def _validate_optional_text(
        name: str,
        value: str | None,
    ) -> None:

        if value is not None:

            if not isinstance(value, str):
                raise TypeError(
                    f"{name} must be a string or None"
                )

    @staticmethod
    def _encode_details(
        details: dict[str, Any] | None,
    ) -> str:
        """
        Encode event metadata using strict JSON.

        Missing numerical values should use None,
        not NaN or infinity.
        """

        if details is None:
            details = {}

        if not isinstance(details, dict):
            raise TypeError(
                "details must be a dictionary or None"
            )

        def check_keys(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            "JSON dictionary keys must be strings"
                        )
                    check_keys(child)

            elif isinstance(value, (list, tuple)):
                for child in value:
                    check_keys(child)

        # Serialise first to reject circular references,
        # unsupported objects and non-finite values.
        encoded = json.dumps(
            details,
            allow_nan=False,
            ensure_ascii=False,
        )

        check_keys(details)

        return encoded
