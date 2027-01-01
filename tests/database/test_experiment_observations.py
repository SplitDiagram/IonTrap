"""Capture, persistence, rollback and manual review through public logger methods."""

from dataclasses import replace
from datetime import datetime, timedelta
import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest

from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_records import IonLabel, LabelStatus


def image_files(storage):
    return set((storage.root_directory / "observations").iterdir())


def test_optional_storage(logger, log_db, attempt_id, capture):
    with pytest.raises(RuntimeError, match="storage"):
        logger.record_observation(attempt_id, "SETUP", capture)
    with pytest.raises(TypeError):
        ExperimentLogger(log_db, observation_storage=object())


def test_raw_capture(observation_logger, reader, attempt_id, storage, capture):
    logger = observation_logger
    parent = logger.record_event(attempt_id, "SETUP", "GROUP", "APPROVED")
    original = capture.pixels.copy()
    key = logger.record_observation(attempt_id, "SETUP", capture, parent_event_id=parent, notes="raw")
    record, = reader.list_observations(attempt_id)
    assert record.observation_id == key and record.attempt_id == attempt_id
    assert record.source_id == capture.source_id and record.notes == "raw"
    assert record.camera_metadata == capture.metadata
    assert record.captured_at == capture.captured_at and record.captured_at.utcoffset() == timedelta(0)
    assert record.image_shape == original.shape and record.image_dtype == str(original.dtype)
    assert record.predicted_label is record.researcher_label is None
    assert record.label_status is LabelStatus.UNREVIEWED
    assert record.roi is record.features is record.feature_version is record.analysis_config is None
    assert record.quality_flags == ()
    start, group, captured = reader.get_attempt_timeline(attempt_id)
    event = captured.event
    assert event.event_id == record.event_id and event.parent_event_id == parent
    assert event.event_type == "IMAGE_CAPTURED" and event.sequence_number == 3
    assert event.details["analysis_status"] == "NOT_PERFORMED"
    assert event.timestamp != record.captured_at
    assert image_files(storage) == {storage.root_directory / record.image_path}
    np.testing.assert_array_equal(capture.pixels, original)
    capture.pixels.fill(0)
    capture.metadata["settings"]["gain"] = 2
    assert reader.get_observation(key).camera_metadata["settings"]["gain"] is None
    np.testing.assert_array_equal(storage.load(record.image_path), original)


def test_invalid_attempts_and_simulation(observation_logger, attempt_id, capture, storage):
    logger = observation_logger
    with pytest.raises(KeyError):
        logger.record_observation("missing", "SETUP", capture)
    logger.end_attempt(attempt_id, "INCOMPLETE")
    with pytest.raises(RuntimeError):
        logger.record_observation(attempt_id, "SETUP", capture)
    laboratory = logger.start_attempt(logger.start_session("Fixture", "LABORATORY"))
    with pytest.raises(ValueError, match="Simulated"):
        logger.record_observation(laboratory, "SETUP", capture)
    assert not image_files(storage)


def test_invalid_parents(observation_logger, reader, attempt_id, storage, capture):
    logger = observation_logger
    other = logger.start_attempt(logger.start_session("Other", "SIMULATED"))
    foreign = reader.get_attempt_timeline(other)[0].event.event_id
    for parent in ("missing", foreign):
        with pytest.raises(sqlite3.IntegrityError):
            logger.record_observation(attempt_id, "SETUP", capture, parent_event_id=parent)
    assert not image_files(storage)
    assert len(reader.get_attempt_timeline(attempt_id)) == 1


@pytest.mark.parametrize("changes,error", [
    ({"captured_at": datetime(2025, 1, 1)}, ValueError),
    ({"metadata": []}, TypeError), ({"metadata": {"gain": float("nan")}}, ValueError),
    ({"metadata": {"nested": [{1: 3}]}}, TypeError),
    ({"metadata": {"other": object()}}, TypeError),
])
def test_invalid_capture(observation_logger, attempt_id, storage, capture, changes, error):
    with pytest.raises(error):
        observation_logger.record_observation(attempt_id, "SETUP", replace(capture, **changes))
    assert not image_files(storage)


@pytest.mark.parametrize("roi,error", [
    ("all", TypeError), ((0, 0, 3), ValueError), ((True, 0, 2, 2), TypeError),
    ((0, 1.5, 2, 2), TypeError), ((-1, 0, 2, 2), ValueError), ((0, -1, 2, 2), ValueError),
    ((0, 0, 0, 1), ValueError), ((0, 0, 2, -1), ValueError),
    ((1, 0, 24, 20), ValueError), ((0, 1, 24, 20), ValueError),
])
def test_invalid_roi(observation_logger, attempt_id, capture, roi, error):
    with pytest.raises(error):
        observation_logger.record_observation(attempt_id, "SETUP", capture, roi=roi)


def test_stored_vector_and_configuration(log_db, observation_logger, attempt_id, capture, analysis, reader):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    record = reader.get_observation(key)
    assert record.roi == analysis["roi"]
    assert record.analysis_config == json.loads(json.dumps(analysis["analysis_config"]))
    features = analysis["features"]
    assert record.feature_version == features.feature_version
    assert record.quality_flags == tuple(features.quality_flags)
    expected = tuple(None if np.isnan(value) else float(value) for value in features.to_vector())
    assert record.features == expected and len(expected) == 13
    assert expected[1] == 0.0 and expected[-1] is None
    with log_db.transaction() as connection:
        encoded = connection.execute("SELECT features FROM observations WHERE observation_id = ?",
                                     (key,)).fetchone()[0]
    assert "null" in encoded and "NaN" not in encoded and json.loads(encoded) == list(expected)


def test_invalid_feature_combinations(observation_logger, attempt_id, capture, analysis, storage):
    logger = observation_logger
    for override in ({"analysis_config": None}, {"analysis_error": "failed"},
                     {"analysis_config": {"gain": float("inf")}}):
        with pytest.raises(ValueError):
            logger.record_observation(attempt_id, "SETUP", capture, **(analysis | override))
    with pytest.raises(ValueError, match="source"):
        logger.record_observation(attempt_id, "SETUP", replace(capture, source_id="other"), **analysis)
    with patch.object(type(analysis["features"]), "to_vector", return_value=np.full(13, np.inf)):
        with pytest.raises(ValueError):
            logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    assert not image_files(storage)


@pytest.mark.parametrize("size", [12, 14])
def test_invalid_v1_length_leaves_no_capture(
        observation_logger, reader, attempt_id, capture, analysis, storage, size):
    with patch.object(analysis["features"], "to_vector", return_value=np.zeros(size)):
        with pytest.raises(ValueError, match="13 values"):
            observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    assert not image_files(storage)
    assert reader.list_observations(attempt_id) == []
    assert len(reader.get_attempt_timeline(attempt_id)) == 1


@pytest.mark.parametrize("flag", ["", " \t ", None])
def test_mutated_invalid_flag_leaves_no_capture(
        observation_logger, reader, attempt_id, capture, analysis, storage, flag):
    analysis["features"].quality_flags.append(flag)
    with pytest.raises(ValueError, match="nonempty strings"):
        observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    assert not image_files(storage)
    assert reader.list_observations(attempt_id) == []
    assert len(reader.get_attempt_timeline(attempt_id)) == 1


def test_future_vector_length_and_empty_flags(observation_logger, reader, attempt_id, capture, analysis):
    features = replace(analysis["features"], feature_version="v2", quality_flags=[])
    analysis["features"] = features
    analysis["analysis_config"]["feature_extraction"]["feature_version"] = "v2"
    with patch.object(features, "to_vector", return_value=np.arange(14, dtype=np.float32)):
        key = observation_logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    record = reader.get_observation(key)
    assert record.feature_version == "v2" and record.features == tuple(range(14))
    assert record.quality_flags == ()


@pytest.mark.parametrize("event_type", ["IMAGE_CAPTURED", " observation_labelled "])
def test_observation_events_require_dedicated_methods(observation_logger, reader, attempt_id, event_type):
    with pytest.raises(ValueError, match="dedicated logger method"):
        observation_logger.record_event(attempt_id, "SETUP", event_type, "COMPLETED")
    assert len(reader.get_attempt_timeline(attempt_id)) == 1


def test_analysis_failure_still_saves_capture(observation_logger, reader, attempt_id, capture, storage):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture, analysis_error="unavailable")
    record = reader.get_observation(key)
    assert not record.has_features and record.quality_flags == ("analysis_failed",)
    event = reader.get_attempt_timeline(attempt_id)[-1].event
    assert event.event_type == "IMAGE_CAPTURED" and event.status.value == "COMPLETED"
    assert event.details["analysis_status"] == "FAILED"
    assert event.details["analysis_error"] == "unavailable"
    np.testing.assert_array_equal(storage.load(record.image_path), capture.pixels)


@pytest.mark.parametrize("stage", ["storage", "event", "observation"])
def test_failure_preserves_history_and_allows_retry(
        stage, log_db, observation_logger, attempt_id, storage, reader, capture, monkeypatch):
    logger = observation_logger
    first = logger.record_observation(attempt_id, "SETUP", capture)
    previous = reader.get_observation(first)
    files = image_files(storage)
    if stage == "storage":
        def fail_save(*args):
            raise OSError("injected")
        monkeypatch.setattr(storage, "save", fail_save)
        error = OSError
    else:
        table = "events" if stage == "event" else "observations"
        with log_db.transaction() as connection:
            connection.execute(f"""CREATE TEMP TRIGGER interrupt BEFORE INSERT ON {table}
                                   BEGIN SELECT RAISE(ABORT, 'injected'); END""")
        error = sqlite3.IntegrityError
    with pytest.raises(error, match="injected"):
        logger.record_observation(attempt_id, "SETUP", capture)
    assert image_files(storage) == files
    assert reader.list_observations(attempt_id) == [previous]
    np.testing.assert_array_equal(storage.load(previous.image_path), capture.pixels)
    assert len(reader.get_attempt_timeline(attempt_id)) == 2
    if stage == "storage":
        monkeypatch.undo()
    else:
        with log_db.transaction() as connection:
            connection.execute("DROP TRIGGER interrupt")
    logger.record_observation(attempt_id, "SETUP", capture)
    assert reader.get_attempt_timeline(attempt_id)[-1].event.sequence_number == 3
    assert len(image_files(storage)) == 2


@pytest.mark.parametrize("label", list(IonLabel))
def test_visual_estimate(observation_logger, reader, attempt_id, capture, label):
    key = observation_logger.record_observation(attempt_id, "SETUP", capture)
    event_id = observation_logger.label_observation(key, label)
    record = reader.get_observation(key)
    event = reader.get_attempt_timeline(attempt_id)[-1].event
    assert record.researcher_label is label and record.label_status is LabelStatus.VISUAL_ESTIMATE
    assert event.event_type == "OBSERVATION_LABELLED" and event.event_id == event_id
    assert event.parent_event_id == record.event_id
    assert event.details["previous_label"] is None
    assert event.details["previous_label_status"] == "UNREVIEWED"
    assert event.details["labelled_by"] == "Synthetic operator"


def test_retrospective_review_and_clear(
        observation_logger, reader, session_id, attempt_id, capture, storage, analysis):
    logger = observation_logger
    key = logger.record_observation(attempt_id, "SETUP", capture, **analysis)
    original = reader.get_observation(key)
    path = storage.root_directory / original.image_path
    saved = path.read_bytes()
    logger.label_observation(key, "UNCERTAIN")
    logger.end_attempt(attempt_id, "INCOMPLETE")
    logger.end_session(session_id)
    logger.label_observation(key, "MULTIPLE", "EXPERIMENTALLY_VERIFIED",
                             labelled_by="Reviewer B", notes="Fixture review")
    reviewed = reader.get_observation(key)
    assert reviewed == replace(original, researcher_label=IonLabel.MULTIPLE,
                               label_status=LabelStatus.EXPERIMENTALLY_VERIFIED)
    logger.label_observation(key, None, LabelStatus.UNREVIEWED)
    assert reader.get_observation(key) == original
    assert path.read_bytes() == saved
    end, revision, clear = [entry.event for entry in reader.get_attempt_timeline(attempt_id)[-3:]]
    assert end.event_type == "ATTEMPT_ENDED"
    assert revision.parent_event_id == clear.parent_event_id == original.event_id
    assert revision.details == {
        "observation_id": key, "previous_label": "UNCERTAIN",
        "previous_label_status": "VISUAL_ESTIMATE", "new_label": "MULTIPLE",
        "new_label_status": "EXPERIMENTALLY_VERIFIED", "labelled_by": "Reviewer B",
        "notes": "Fixture review",
    }
    assert clear.details["previous_label_status"] == "EXPERIMENTALLY_VERIFIED"
    assert clear.details["new_label"] is None
    with pytest.raises(RuntimeError):
        logger.record_observation(attempt_id, "SETUP", capture)
    with pytest.raises(RuntimeError):
        logger.record_event(attempt_id, "SETUP", "ACTION", "COMPLETED")


def test_invalid_annotations(observation_logger, attempt_id, capture, reader):
    logger = observation_logger
    key = logger.record_observation(attempt_id, "SETUP", capture)
    for label, status in [(None, "VISUAL_ESTIMATE"), (None, "EXPERIMENTALLY_VERIFIED"),
                          ("NONE", "UNREVIEWED"), ("BAD", "VISUAL_ESTIMATE"), ("SINGLE", "BAD")]:
        with pytest.raises(ValueError):
            logger.label_observation(key, label, status)
    with pytest.raises(KeyError):
        logger.label_observation("missing", "NONE")
    assert not reader.get_observation(key).is_labelled
    assert len(reader.get_attempt_timeline(attempt_id)) == 2


def test_label_update_rollback(log_db, observation_logger, reader, attempt_id, capture):
    logger = observation_logger
    key = logger.record_observation(attempt_id, "SETUP", capture)
    logger.label_observation(key, "NONE")
    prior = reader.get_attempt_timeline(attempt_id)
    with log_db.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER interrupt BEFORE UPDATE ON observations
                              BEGIN SELECT RAISE(ABORT, 'label failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="label failure"):
        logger.label_observation(key, "CLOUD")
    assert reader.get_attempt_timeline(attempt_id) == prior
    assert reader.get_observation(key).researcher_label is IonLabel.NONE
