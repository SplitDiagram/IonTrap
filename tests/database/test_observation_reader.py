"""Observation retrieval and handling of externally malformed metadata."""

from dataclasses import replace
from datetime import timedelta
import json

import numpy as np
import pytest

from src.database.experiment_records import IonLabel, LabelStatus


def test_lookup_order_and_attempt_isolation(observation_logger, attempt_id, capture, reader):
    logger = observation_logger
    assert reader.list_observations(attempt_id) == []
    start = reader.get_attempt_timeline(attempt_id)[0].event
    assert reader.get_observation_for_event(start.event_id) is None
    first = logger.record_observation(attempt_id, "SETUP", capture)
    earlier = replace(capture, captured_at=capture.captured_at - timedelta(minutes=1))
    second = logger.record_observation(attempt_id, "SETUP", earlier)
    other = logger.start_attempt(logger.start_session("Demo", "SIMULATED"))
    third = logger.record_observation(other, "SETUP", capture)
    records = reader.list_observations(attempt_id)
    assert [record.observation_id for record in records] == [first, second]
    assert reader.list_observations(other) == [reader.get_observation(third)]
    for record in records:
        assert reader.get_observation_for_event(record.event_id) == record
    for lookup in (reader.get_observation, reader.get_observation_for_event, reader.list_observations):
        with pytest.raises(KeyError):
            lookup("missing")


def test_read_after_reopen_without_modification(
        log_db, observation_logger, attempt_id, capture, analysis, reader, storage):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    log_db.close()
    log_db.open()
    with log_db.transaction() as connection:
        changes = connection.total_changes
    record = reader.get_observation(key)
    assert record.image_shape == (20, 24) and record.roi == (2, 1, 16, 16)
    assert record.camera_metadata == capture.metadata
    assert record.features == tuple(None if np.isnan(value) else float(value)
                                    for value in analysis["features"].to_vector())
    assert record.features[-1] is None
    assert record.feature_version == analysis["features"].feature_version
    assert record.analysis_config == json.loads(json.dumps(analysis["analysis_config"]))
    assert record.quality_flags == tuple(analysis["features"].quality_flags)
    np.testing.assert_array_equal(storage.load(record.image_path), capture.pixels)
    (storage.root_directory / record.image_path).unlink()
    assert reader.get_observation_for_event(record.event_id) == record
    assert reader.list_observations(attempt_id) == [record]
    record.camera_metadata["settings"].clear()
    assert reader.get_observation(key).camera_metadata == capture.metadata
    assert connection.total_changes == changes


def test_independent_prediction(log_db, observation_logger, attempt_id, capture, reader):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture)
    with log_db.transaction() as connection:
        connection.execute("UPDATE observations SET predicted_label = ? WHERE observation_id = ?",
                           ("CLOUD", key))
    observation_logger.label_observation(key, "SINGLE", "EXPERIMENTALLY_VERIFIED")
    record = reader.get_observation(key)
    assert record.predicted_label is IonLabel.CLOUD
    assert record.researcher_label is IonLabel.SINGLE
    assert record.label_status is LabelStatus.EXPERIMENTALLY_VERIFIED


@pytest.mark.parametrize("column,invalid", [
    ("camera_metadata", "{"), ("camera_metadata", "[]"), ("camera_metadata", '{"bad":NaN}'),
    ("camera_metadata", '{"bad":[1e999]}'), ("analysis_config", "[]"),
    ("image_shape", "[20]"), ("image_shape", "[0,24]"), ("image_shape", "[20,24,2]"),
    ("image_shape", "[20,true]"), ("roi", "[0,0,1]"), ("roi", "[0,0,25,1]"),
    ("roi", "[-1,0,1,1]"), ("roi", "[1,1,0,2]"), ("roi", "[false,0,1,1]"),
    ("features", "[]"), ("features", "[true]"), ("features", "[Infinity]"),
    ("features", '["bad"]'), ("features", "[1e999]"),
    ("quality_flags", "{}"), ("quality_flags", "[null]"), ("quality_flags", '["  "]'),
    ("quality_flags", '[""]'),
])
def test_malformed_metadata(log_db, observation_logger, attempt_id, capture, reader, column, invalid):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture)
    with log_db.transaction() as connection:
        connection.execute(f"UPDATE observations SET {column} = ? WHERE observation_id = ?",
                           (invalid, key))
    with pytest.raises(ValueError):
        reader.get_observation(key)


@pytest.mark.parametrize("size", [12, 14])
def test_invalid_v1_vector_length(log_db, observation_logger, attempt_id, capture, analysis, reader, size):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    with log_db.transaction() as connection:
        connection.execute("UPDATE observations SET features = ? WHERE observation_id = ?",
                           (json.dumps([0.0] * size), key))
    with pytest.raises(ValueError):
        reader.get_observation(key)
