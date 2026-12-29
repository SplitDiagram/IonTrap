"""Isolated Stage 3 logging fixtures."""

import pytest

from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.experiment_records import SessionMode
from src.database.parameter_definition import ParameterDefinition
from src.database.parameter_registry import ParameterRegistry


@pytest.fixture
def log_db(tmp_path):
    with ExperimentDatabase(tmp_path / "history.db") as database:
        ParameterRegistry(database).register_many([
            *DEFAULT_PARAMETERS,
            ParameterDefinition("flag", "Demo flag", "BOOLEAN", "CONFIGURATION"),
            ParameterDefinition("message", "Demo text", "TEXT", "CONFIGURATION"),
            ParameterDefinition("offset", "Demo offset", "FLOAT", "CONTROL", "ticks"),
        ])
        yield database


@pytest.fixture
def logger(log_db):
    return ExperimentLogger(log_db)


@pytest.fixture
def reader(log_db):
    return ExperimentReader(log_db)


@pytest.fixture
def session_id(logger):
    return logger.start_session("Synthetic operator", SessionMode.SIMULATED)


@pytest.fixture
def attempt_id(logger, session_id):
    return logger.start_attempt(session_id)


@pytest.fixture
def observations(log_db, logger, attempt_id):
    """Only relationship placeholders, with no actual files."""
    for label in ("before", "after"):
        event_id = logger.record_event(attempt_id, "SETUP", "PLACEHOLDER", "COMPLETED")
        with log_db.transaction() as connection:
            connection.execute(
                """INSERT INTO observations
                   (observation_id, attempt_id, event_id, source_id, image_path,
                    captured_at, image_shape, image_dtype)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (label, attempt_id, event_id, label, "dummy.npy",
                 "2025-01-01T00:00:00+00:00", "[1,1]", "uint8"),
            )
    return {"before_observation_id": "before", "after_observation_id": "after"}
