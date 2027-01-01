"""Shared fixtures for isolated logging and observation tests."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.experiment_records import SessionMode
from src.database.observation_storage import ObservationStorage
from src.hardware.camera_adapter import CameraCapture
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
def storage(tmp_path):
    return ObservationStorage(tmp_path)


@pytest.fixture
def observation_logger(log_db, storage):
    return ExperimentLogger(log_db, observation_storage=storage)


@pytest.fixture
def capture():
    timestamp = datetime(2025, 1, 1, 11, tzinfo=timezone(timedelta(hours=11)))
    return CameraCapture(np.full((20, 24), 1024, dtype=np.uint16), "test.npy", timestamp,
                         {"simulated": True, "settings": {"gain": None}})


@pytest.fixture
def analysis(capture):
    from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
    from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
    from src.preprocessing.image_preprocessor import ImagePreprocessor
    from src.preprocessing.preprocessing_config import PreprocessingConfig
    from src.services.vision_service import VisionService

    preprocessing = PreprocessingConfig(roi=(2, 1, 16, 16), output_size=(16, 16), signal_scale=4095)
    extraction = FeatureExtractionConfig()
    service = VisionService(ImagePreprocessor(preprocessing), ImageFeatureExtractor(extraction))
    return dict(features=service.analyze(capture), roi=preprocessing.roi,
                analysis_config={"preprocessing": asdict(preprocessing),
                                 "feature_extraction": asdict(extraction)})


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
