
import json
import sqlite3
import math

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from .observation_storage import ObservationStorage

from .experiment_database import ExperimentDatabase
from .parameter_registry import ParameterRegistry

from .parameter_definition import (
    ParameterRole,
    ParameterValue,
)

from ..hardware.camera_adapter import CameraCapture

from ..classification_system.feature_extraction.image_features import (
    ImageFeatures,
)

from .experiment_records import (
    SessionMode,
    AttemptOutcome,
    ExperimentPhase,
    EventStatus,
    ParameterSource,
    ParameterEntry,
    IonLabel,
    LabelStatus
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
        observation_storage: ObservationStorage | None = None,
    ) -> None:

        if not isinstance(database, ExperimentDatabase):
            raise TypeError(
                "database must be an ExperimentDatabase"
            )

        if not database.is_open:
            raise RuntimeError("Database must be open")

        if (
            observation_storage is not None
            and not isinstance(
                observation_storage,
                ObservationStorage,
            )
        ):
            raise TypeError(
                "Invalid observation storage"
            )

        self._database = database

        self._registry = ParameterRegistry(database)

        self._observation_storage = observation_storage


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

        # Dedicated methods keep these events consistent with their records.
        if event_type.upper() in (
            "ATTEMPT_STARTED",
            "ATTEMPT_ENDED",
            "IMAGE_CAPTURED",
            "OBSERVATION_LABELLED",
        ):
            raise ValueError(
                f"Use the dedicated logger method for {event_type}"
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

    
    def record_observation(
        self,
        attempt_id: str,
        phase: ExperimentPhase,
        capture: CameraCapture,
        *,
        features: ImageFeatures | None = None,
        roi: tuple[int, int, int, int] | None = None,
        analysis_config: dict[str, Any] | None = None,
        parent_event_id: str | None = None,
        analysis_error: str | None = None,
        notes: str | None = None,
    ) -> str:
        """
        Save a raw camera frame and its scientific metadata.

        Feature extraction and classification are optional.

        Creates an IMAGE_CAPTURED event and its associated
        observation in one database transaction.
        """

        self._validate_text("attempt_id", attempt_id)
        self._validate_optional_text("notes", notes)

        self._validate_optional_text(
            "parent_event_id",
            parent_event_id,
        )

        self._validate_optional_text(
            "analysis_error",
            analysis_error,
        )

        phase = ExperimentPhase(phase)

        if self._observation_storage is None:
            raise RuntimeError(
                "Observation storage is not configured"
            )

        if not isinstance(capture, CameraCapture):
            raise TypeError(
                "capture must be a CameraCapture"
            )

        self._validate_text(
            "source_id",
            capture.source_id,
        )

        captured_at = self._encode_timestamp(
            capture.captured_at
        )

        # Validate the frame before making an independent copy.
        ObservationStorage._validate_image(
            capture.pixels
        )

        pixels = capture.pixels.copy()

        if roi is not None:

            self._validate_roi(
                roi,
                pixels.shape,
            )

        # ----------------------------------------------
        # Prepare camera metadata and analysis results.
        # ----------------------------------------------

        if not isinstance(capture.metadata, dict):
            raise TypeError(
                "Camera metadata must be a dictionary"
            )

        camera_metadata_json = self._encode_details(
            capture.metadata
        )

        features_json = None
        feature_version = None
        quality_flags = []

        if features is not None:

            if not isinstance(features, ImageFeatures):
                raise TypeError(
                    "features must be an ImageFeatures object"
                )

            if features.source_id != capture.source_id:
                raise ValueError(
                    "Feature source does not match capture source"
                )

            if analysis_config is None:
                raise ValueError(
                    "Analysis configuration is required "
                    "when recording extracted features"
                )

            if analysis_error is not None:
                raise ValueError(
                    "Cannot supply both features and "
                    "an analysis error"
                )

            features_json = self._encode_feature_vector(
                features
            )

            feature_version = features.feature_version

            self._validate_text(
                "feature_version",
                feature_version,
            )

            quality_flags = list(
                features.quality_flags
            )

        elif analysis_error is not None:

            quality_flags.append(
                "analysis_failed"
            )

        analysis_config_json = (
            self._encode_details(analysis_config)
            if analysis_config is not None
            else None
        )

        if not all(
            isinstance(flag, str)
            and bool(flag.strip())
            for flag in quality_flags
        ):
            raise ValueError(
                "Quality flags must be nonempty strings"
            )

        details_json = self._encode_details({
            "source_id": capture.source_id,
            "analysis_status": (
                "COMPLETED"
                if features is not None
                else "FAILED"
                if analysis_error is not None
                else "NOT_PERFORMED"
            ),
            "analysis_error": analysis_error,
        })

        observation_id = self._new_id()

        # ----------------------------------------------
        # Check that the attempt is available.
        # ----------------------------------------------

        with self._database.transaction() as connection:

            attempt = self._require_active_attempt(
                connection,
                attempt_id,
            )

            if (
                attempt["session_mode"] == "LABORATORY"
                and capture.metadata.get("simulated") is True
            ):
                raise ValueError(
                    "Simulated images cannot be recorded "
                    "in a laboratory session"
                )

        # ----------------------------------------------
        # Save the original image outside the database.
        # ----------------------------------------------

        image_path = self._observation_storage.save(
            observation_id,
            pixels,
        )

        # ----------------------------------------------
        # Save the event and observation atomically.
        # ----------------------------------------------

        try:

            with self._database.transaction() as connection:

                # Recheck because file saving happened
                # outside the database transaction.
                attempt = self._require_active_attempt(
                    connection,
                    attempt_id,
                )

                event_id = self._insert_event(
                    connection=connection,
                    attempt_id=attempt_id,
                    phase=phase,
                    event_type="IMAGE_CAPTURED",
                    status=EventStatus.COMPLETED,
                    details_json=details_json,
                    timestamp=self._utc_now(),
                    parent_event_id=parent_event_id,
                )

                connection.execute(
                    """
                    INSERT INTO observations (
                        observation_id,
                        attempt_id,
                        event_id,
                        source_id,
                        image_path,
                        captured_at,
                        image_shape,
                        image_dtype,
                        camera_metadata,
                        roi,
                        researcher_label,
                        label_status,
                        predicted_label,
                        features,
                        feature_version,
                        analysis_config,
                        quality_flags,
                        notes
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        observation_id,
                        attempt_id,
                        event_id,
                        capture.source_id,
                        image_path,
                        captured_at,
                        json.dumps(list(pixels.shape)),
                        str(pixels.dtype),
                        camera_metadata_json,
                        (
                            json.dumps(list(roi))
                            if roi is not None
                            else None
                        ),
                        None,
                        LabelStatus.UNREVIEWED.value,
                        None,
                        features_json,
                        feature_version,
                        analysis_config_json,
                        json.dumps(quality_flags),
                        notes,
                    ),
                )

        except BaseException:

            # The database transaction failed.
            # Remove the image that we just created.
            self._observation_storage.remove(
                image_path
            )

            raise

        return observation_id


    
    def label_observation(
        self,
        observation_id: str,
        label: IonLabel | None,
        label_status: LabelStatus = LabelStatus.VISUAL_ESTIMATE,
        *,
        notes: str | None = None,
        labelled_by: str | None = None,
    ) -> str:
        """
        Record or revise a researcher's observation label.

        The observations table holds the latest assessment.
        Every assessment is also recorded in the event history.

        Historical observations may be labelled after an
        attempt has finished.
        """

        self._validate_text(
            "observation_id",
            observation_id,
        )

        self._validate_optional_text("notes", notes)

        if labelled_by is not None:
            self._validate_text(
                "labelled_by",
                labelled_by,
            )

        label_status = LabelStatus(label_status)

        if label is not None:
            label = IonLabel(label)

        if label_status == LabelStatus.UNREVIEWED:

            if label is not None:
                raise ValueError(
                    "Unreviewed observations cannot have a label"
                )

        elif label is None:

            raise ValueError(
                "A reviewed observation requires a label"
            )

        with self._database.transaction() as connection:

            observation = connection.execute(
                """
                SELECT
                    o.*,
                    s.operator
                FROM observations AS o
                JOIN attempts AS a
                    ON a.attempt_id = o.attempt_id
                JOIN sessions AS s
                    ON s.session_id = a.session_id
                WHERE o.observation_id = ?
                """,
                (observation_id,),
            ).fetchone()

            if observation is None:
                raise KeyError(
                    f"Unknown observation: {observation_id}"
                )

            new_label = (
                label.value
                if label is not None
                else None
            )

            details_json = self._encode_details({
                "observation_id": observation_id,

                "previous_label":
                    observation["researcher_label"],

                "previous_label_status":
                    observation["label_status"],

                "new_label": new_label,

                "new_label_status":
                    label_status.value,

                "labelled_by": (
                    labelled_by
                    if labelled_by is not None
                    else observation["operator"]
                ),

                "notes": notes,
            })

            event_id = self._insert_event(
                connection=connection,
                attempt_id=observation["attempt_id"],
                phase=ExperimentPhase.ASSESSMENT,
                event_type="OBSERVATION_LABELLED",
                status=EventStatus.COMPLETED,
                details_json=details_json,
                timestamp=self._utc_now(),
                parent_event_id=observation["event_id"],
            )

            connection.execute(
                """
                UPDATE observations
                SET researcher_label = ?,
                    label_status = ?
                WHERE observation_id = ?
                """,
                (
                    new_label,
                    label_status.value,
                    observation_id,
                ),
            )

        return event_id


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


    
    @staticmethod
    def _encode_feature_vector(
        features: ImageFeatures,
    ) -> str:
        """
        Encode the existing evidence vector as strict JSON.

        Unavailable features represented by NaN become null.
        Infinite values are rejected.
        """

        vector = features.to_vector()

        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(
                "Feature vector must be one-dimensional "
                "and nonempty"
            )

        if features.feature_version == "v1" and vector.size != 13:
            raise ValueError(
                "V1 feature vectors must contain 13 values"
            )

        encoded = []

        for value in vector:

            value = float(value)

            if math.isnan(value):

                encoded.append(None)

            elif not math.isfinite(value):

                raise ValueError(
                    "Feature vector contains infinity"
                )

            else:

                encoded.append(value)

        return json.dumps(
            encoded,
            allow_nan=False,
        )


    @staticmethod
    def _validate_roi(
        roi: tuple[int, int, int, int],
        image_shape: tuple[int, ...],
    ) -> None:
        """Validate ROI coordinates against the original frame."""

        if not isinstance(roi, (tuple, list)):
            raise TypeError(
                "ROI must contain x, y, width and height"
            )

        if len(roi) != 4:
            raise ValueError(
                "ROI must contain four coordinates"
            )

        if not all(type(value) is int for value in roi):
            raise TypeError(
                "ROI coordinates must be integers"
            )

        x, y, width, height = roi

        if x < 0 or y < 0:
            raise ValueError(
                "ROI origin cannot be negative"
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                "ROI dimensions must be positive"
            )

        image_height, image_width = image_shape[:2]

        if (
            x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(
                "ROI extends beyond the original image"
            )

