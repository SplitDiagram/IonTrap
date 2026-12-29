
"""
SQLite schema for the ion-trap experiment database.

The schema stores experimental sessions, attempts, events,
observations, parameter definitions and parameter values.

This module defines the database structure only.
It does not open connections or execute SQL.
"""


SCHEMA_VERSION = 1


REQUIRED_TABLES = (
    "sessions",
    "attempts",
    "events",
    "observations",
    "parameter_definitions",
    "parameter_values",
)


SCHEMA_STATEMENTS = (

    # --------------------------------------------------
    # 1. SESSIONS
    # --------------------------------------------------

    """
    CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY NOT NULL,

        operator TEXT NOT NULL
            CHECK (length(trim(operator)) > 0),

        mode TEXT NOT NULL
            CHECK (mode IN (
                'SIMULATED',
                'LABORATORY'
            )),

        started_at TEXT NOT NULL,
        ended_at TEXT,

        notes TEXT
    )
    """,

    # --------------------------------------------------
    # 2. ATTEMPTS
    # --------------------------------------------------

    """
    CREATE TABLE attempts (
        attempt_id TEXT PRIMARY KEY NOT NULL,

        session_id TEXT NOT NULL,

        started_at TEXT NOT NULL,
        ended_at TEXT,

        outcome TEXT
            CHECK (outcome IN (
                'SUCCESS',
                'FAILED',
                'ABORTED',
                'INCOMPLETE'
            )),

        notes TEXT,

        CHECK (
            (ended_at IS NULL AND outcome IS NULL)
            OR
            (ended_at IS NOT NULL AND outcome IS NOT NULL)
        ),

        FOREIGN KEY (session_id)
            REFERENCES sessions(session_id)
    )
    """,

    # --------------------------------------------------
    # 3. EVENTS
    # --------------------------------------------------

    """
    CREATE TABLE events (
        event_id TEXT PRIMARY KEY NOT NULL,

        attempt_id TEXT NOT NULL,

        sequence_number INTEGER NOT NULL
            CHECK (
                typeof(sequence_number) = 'integer'
                AND sequence_number > 0
            ),

        timestamp TEXT NOT NULL,

        phase TEXT NOT NULL
            CHECK (phase IN (
                'SETUP',
                'ABLATION',
                'ISOLATION',
                'ASSESSMENT'
            )),

        event_type TEXT NOT NULL
            CHECK (length(trim(event_type)) > 0),

        status TEXT NOT NULL
            CHECK (status IN (
                'REQUESTED',
                'APPROVED',
                'REJECTED',
                'COMPLETED',
                'REPORTED_COMPLETED',
                'VERIFIED',
                'FAILED',
                'UNVERIFIED'
            )),

        details TEXT NOT NULL DEFAULT '{}',

        parent_event_id TEXT,

        before_observation_id TEXT,
        after_observation_id TEXT,

        UNIQUE (attempt_id, sequence_number),
        UNIQUE (attempt_id, event_id),

        CHECK (
            parent_event_id IS NULL
            OR parent_event_id != event_id
        ),

        FOREIGN KEY (attempt_id)
            REFERENCES attempts(attempt_id),

        FOREIGN KEY (attempt_id, parent_event_id)
            REFERENCES events(attempt_id, event_id),

        FOREIGN KEY (attempt_id, before_observation_id)
            REFERENCES observations(
                attempt_id, observation_id
            ),

        FOREIGN KEY (attempt_id, after_observation_id)
            REFERENCES observations(
                attempt_id, observation_id
            )
    )
    """,

    # --------------------------------------------------
    # 4. OBSERVATIONS
    # --------------------------------------------------

    """
    CREATE TABLE observations (
        observation_id TEXT PRIMARY KEY NOT NULL,

        attempt_id TEXT NOT NULL,
        event_id TEXT NOT NULL UNIQUE,

        source_id TEXT NOT NULL,
        image_path TEXT NOT NULL,

        captured_at TEXT NOT NULL,

        image_shape TEXT NOT NULL,
        image_dtype TEXT NOT NULL,

        camera_metadata TEXT NOT NULL DEFAULT '{}',
        roi TEXT,

        researcher_label TEXT
            CHECK (researcher_label IN (
                'NONE',
                'SINGLE',
                'MULTIPLE',
                'CLOUD',
                'UNCERTAIN'
            )),

        label_status TEXT NOT NULL DEFAULT 'UNREVIEWED'
            CHECK (label_status IN (
                'UNREVIEWED',
                'VISUAL_ESTIMATE',
                'EXPERIMENTALLY_VERIFIED'
            )),

        predicted_label TEXT
            CHECK (predicted_label IN (
                'NONE',
                'SINGLE',
                'MULTIPLE',
                'CLOUD',
                'UNCERTAIN'
            )),

        features TEXT,
        feature_version TEXT,
        analysis_config TEXT,

        quality_flags TEXT NOT NULL DEFAULT '[]',

        notes TEXT,

        UNIQUE (attempt_id, observation_id),

        CHECK (
            (
                label_status = 'UNREVIEWED'
                AND researcher_label IS NULL
            )
            OR
            (
                label_status != 'UNREVIEWED'
                AND researcher_label IS NOT NULL
            )
        ),

        FOREIGN KEY (attempt_id, event_id)
            REFERENCES events(attempt_id, event_id)
    )
    """,

    # --------------------------------------------------
    # 5. PARAMETER DEFINITIONS
    # --------------------------------------------------

    """
    CREATE TABLE parameter_definitions (
        parameter_id TEXT PRIMARY KEY NOT NULL,

        display_name TEXT NOT NULL
            CHECK (length(trim(display_name)) > 0),

        unit TEXT,

        data_type TEXT NOT NULL
            CHECK (data_type IN (
                'INTEGER',
                'FLOAT',
                'BOOLEAN',
                'TEXT'
            )),

        role TEXT NOT NULL
            CHECK (role IN (
                'CONFIGURATION',
                'CONTROL',
                'MEASUREMENT'
            )),

        description TEXT
    )
    """,

    # --------------------------------------------------
    # 6. PARAMETER VALUES
    # --------------------------------------------------

    """
    CREATE TABLE parameter_values (
        value_id TEXT PRIMARY KEY NOT NULL,

        event_id TEXT NOT NULL,
        parameter_id TEXT NOT NULL,

        value TEXT NOT NULL,

        source TEXT NOT NULL
            CHECK (source IN (
                'MANUAL',
                'CONFIGURATION',
                'REQUESTED',
                'REPORTED_APPLIED',
                'DEVICE_READBACK',
                'IMPORTED',
                'SIMULATED'
            )),

        measured_at TEXT,

        FOREIGN KEY (event_id)
            REFERENCES events(event_id),

        FOREIGN KEY (parameter_id)
            REFERENCES parameter_definitions(parameter_id)
    )
    """,

    # --------------------------------------------------
    # INDEXES
    # --------------------------------------------------

    """
    CREATE INDEX idx_attempts_session
        ON attempts(session_id)
    """,

    """
    CREATE INDEX idx_events_parent
        ON events(attempt_id, parent_event_id)
    """,

    """
    CREATE INDEX idx_events_before_observation
        ON events(attempt_id, before_observation_id)
    """,

    """
    CREATE INDEX idx_events_after_observation
        ON events(attempt_id, after_observation_id)
    """,

    """
    CREATE INDEX idx_observations_label
        ON observations(researcher_label, label_status)
    """,

    """
    CREATE INDEX idx_parameter_values_event
        ON parameter_values(event_id)
    """,

    """
    CREATE INDEX idx_parameter_values_parameter
        ON parameter_values(parameter_id)
    """,
)
