"""Exercise real SQLite, camera, analysis and observation storage through the controller."""

from dataclasses import asdict, replace
from datetime import timedelta
import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest

from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.database.experiment_records import IonLabel, LabelStatus
from src.hardware.camera_adapter import CameraCapture
from src.hardware.simulated_trap import AblationConfig, SimulationApproval
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.services.image_display_processor import ImageDisplayProcessor
from src.services.vision_service import VisionService


def fresh_frame(controller):
    result = controller.get_timeline()[-1].event
    assert result.event_type == "ACTION_RESULT"
    return replace(controller.capture_image(), captured_at=result.timestamp + timedelta(milliseconds=1))


def test_preview_selection_display_and_analysis(ready, simulation):
    files = simulation.storage.root_directory / "observations"
    prior = ready.get_timeline()
    selected = ready.capture_image()
    assert isinstance(selected, CameraCapture) and selected.captured_at.utcoffset() is not None
    original = np.load(simulation.images / selected.source_id, allow_pickle=False)
    assert original.dtype == selected.pixels.dtype == np.uint16
    assert ready.capture_image().source_id != selected.source_id
    assert not list(files.iterdir()) and ready.get_timeline() == prior
    service = VisionService(ImagePreprocessor(simulation.preprocessing_config),
                            ImageFeatureExtractor(simulation.feature_config))
    expected = service.analyze(selected)
    first = ImageDisplayProcessor.stretch(selected.pixels, 0, 4095)
    second = ImageDisplayProcessor.stretch(selected.pixels, 500, 1000)
    assert not np.array_equal(first, second)
    with patch.object(simulation.camera, "capture_image", side_effect=AssertionError):
        key = ready.capture_observation(capture=selected)
    record, = ready.get_observations()
    assert record.observation_id == ready.latest_observation_id == key
    assert record.source_id == selected.source_id and record.captured_at == selected.captured_at
    assert record.camera_metadata == selected.metadata
    assert record.roi is None and record.predicted_label is record.researcher_label is None
    assert list(files.iterdir()) == [simulation.storage.root_directory / record.image_path]
    np.testing.assert_array_equal(selected.pixels, original)
    np.testing.assert_array_equal(simulation.storage.load(record.image_path), original)
    assert record.features == tuple(None if np.isnan(value) else float(value) for value in expected.to_vector())
    assert record.feature_version == expected.feature_version
    assert record.quality_flags == tuple(expected.quality_flags)
    config = {"preprocessing": asdict(simulation.preprocessing_config),
              "feature_extraction": asdict(simulation.feature_config)}
    assert record.analysis_config == json.loads(json.dumps(config))
    assert ready.get_timeline()[-1].event.event_id == record.event_id


def test_roi_changes_do_not_rewrite_history(ready, simulation):
    frame = ready.capture_image()
    ready.capture_observation(frame)
    initial, = ready.get_observations()
    roi = (4, 2, 24, 16)
    ready.set_analysis_roi(roi)
    ready.capture_observation(frame)
    ready.set_analysis_roi(None)
    ready.capture_observation(frame)
    first, cropped, last = ready.get_observations()
    assert first == initial and first.features == last.features
    assert first.roi is last.roi is None
    assert cropped.roi == roi and cropped.analysis_config["preprocessing"]["roi"] == list(roi)
    assert cropped.features != first.features
    np.testing.assert_array_equal(simulation.storage.load(cropped.image_path), frame.pixels)


@pytest.mark.parametrize("invalid_roi", [False, True])
def test_analysis_failure_preserves_raw_frame(ready, simulation, invalid_roi):
    capture = ready.capture_image()
    if invalid_roi:
        ready.set_analysis_roi((0, 0, 1000, 3))
        ready.capture_observation(capture)
    else:
        with patch.object(VisionService, "analyze", side_effect=ValueError("analysis unavailable")):
            ready.capture_observation(capture)
    record, = ready.get_observations()
    assert record.roi is record.features is record.predicted_label is None
    assert "analysis_failed" in record.quality_flags
    if invalid_roi:
        assert record.analysis_config["preprocessing"]["roi"] == [0, 0, 1000, 3]
    event = ready.get_timeline()[-1].event
    assert event.status.value == "COMPLETED" and event.details["analysis_status"] == "FAILED"
    assert event.details["analysis_error"]
    np.testing.assert_array_equal(simulation.storage.load(record.image_path), capture.pixels)


@pytest.mark.parametrize("loading", [False, True])
def test_pending_linkage_and_history(ready, simulation, loading):
    before = ready.capture_observation()
    if loading:
        ready.prepare_ablation(AblationConfig())
        action = ready.execute_ablation(SimulationApproval("tester", True))
    else:
        action = ready.set_fdt_amplitude(2)
    assert action == ready.pending_action_id and ready.latest_observation_id is None
    frame = fresh_frame(ready)
    for command in (lambda: ready.set_ndt_amplitude(1), lambda: ready.prepare_ablation(AblationConfig()),
                    lambda: ready.end_attempt("INCOMPLETE")):
        with pytest.raises(RuntimeError):
            command()
    with pytest.raises(ValueError):
        ready.capture_after_observation("missing")
    manual = ready.capture_observation()
    assert ready.pending_action_id == action
    with pytest.raises(ValueError):
        ready.complete_assessment(action, manual)
    after = ready.capture_after_observation(action, capture=frame, notes="demo")
    assert ready.latest_observation_id == after and ready.pending_action_id is None
    events = {item.event.event_id: item.event for item in ready.get_timeline()}
    assert events[action].before_observation_id == before
    capture = events[simulation.reader.get_observation(after).event_id]
    assert capture.parent_event_id == action and capture.phase == events[action].phase
    assessment = ready.get_timeline()[-1].event
    assert assessment.event_type == "ACTION_ASSESSED" and assessment.parent_event_id == action
    assert (assessment.before_observation_id, assessment.after_observation_id) == (before, after)
    with pytest.raises(ValueError):
        ready.complete_assessment(action, after)
    later = ready.set_trap_drive(3)
    with pytest.raises(ValueError):
        ready.complete_assessment(later, after)


def test_dismissal_and_cross_attempt_guards(ready):
    previous = ready.capture_observation()
    ready.end_attempt("INCOMPLETE")
    ready.start_attempt()
    before = ready.capture_observation()
    action = ready.set_trap_drive(1)
    assert ready.get_timeline()[-2].event.before_observation_id == before
    with pytest.raises(ValueError, match="another attempt"):
        ready.complete_assessment(action, previous)
    with pytest.raises(ValueError):
        ready.dismiss_pending_action(" ")
    ready.dismiss_pending_action("Skipped for demo")
    event = ready.get_timeline()[-1].event
    assert event.event_type == "ACTION_ASSESSMENT_SKIPPED" and event.status.value == "UNVERIFIED"
    assert event.parent_event_id == action and event.details["reason"] == "Skipped for demo"
    assert ready.pending_action_id is ready.latest_observation_id is None
    ready.set_endcap(1, 0.5)
    assert ready.get_timeline()[-2].event.before_observation_id is None


def test_after_requires_new_aware_frame(ready):
    old = ready.capture_image()
    action = ready.set_trap_drive(1)
    result = ready.get_timeline()[-1].event
    for timestamp in (old.captured_at, result.timestamp, result.timestamp.replace(tzinfo=None)):
        with pytest.raises(ValueError):
            ready.capture_after_observation(action, replace(old, captured_at=timestamp))
    assert ready.pending_action_id == action and not ready.get_observations()


def test_assessment_recovery_reuses_saved_capture(ready, simulation):
    before = ready.capture_observation()
    action = ready.set_trap_drive(2)
    with simulation.database.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER interrupt BEFORE INSERT ON events
                              WHEN NEW.event_type = 'ACTION_ASSESSED'
                              BEGIN SELECT RAISE(ABORT, 'assessment failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="assessment failed"):
        ready.capture_after_observation(action, fresh_frame(ready))
    after = ready.latest_observation_id
    assert ready.pending_action_id == action and after != before
    assert ready.get_timeline()[-1].event.event_type == "IMAGE_CAPTURED"
    with simulation.database.transaction() as connection:
        connection.execute("DROP TRIGGER interrupt")
    with patch.object(simulation.camera, "capture_image", side_effect=AssertionError), \
            patch.object(simulation.reader, "get_attempt_timeline",
                         wraps=simulation.reader.get_attempt_timeline) as lookup:
        with pytest.raises(RuntimeError, match="complete_assessment"):
            ready.capture_after_observation(action)
        assert lookup.call_count == 1
        assessment = ready.complete_assessment(action, after)
    assert ready.pending_action_id is None and ready.get_timeline()[-1].event.event_id == assessment
    assert [item.observation_id for item in ready.get_observations()] == [before, after]
    assert len(list((simulation.storage.root_directory / "observations").glob("*.npy"))) == 2


def test_closed_history_reopens_with_retrospective_labels(ready, simulation):
    attempt = ready.attempt_id
    ready.record_initial_parameters({"trap_drive_amp": 2.0})
    ready.prepare_ablation(AblationConfig())
    ready.execute_ablation(SimulationApproval("tester", True))
    ready.record_ablation_current(0.0)
    ready.dismiss_pending_action("History fixture")
    key = ready.capture_observation()
    ready.label_observation(key, IonLabel.UNCERTAIN)
    ready.end_attempt("INCOMPLETE")
    ready.end_session()
    ready.label_observation(key, IonLabel.SINGLE, LabelStatus.EXPERIMENTALLY_VERIFIED,
                            labelled_by="Fixture reviewer")
    timeline = ready.get_timeline(attempt)
    observations = ready.get_observations(attempt)
    assert [item.event.sequence_number for item in timeline] == list(range(1, len(timeline) + 1))
    assert timeline[-2].event.event_type == "ATTEMPT_ENDED"
    assert timeline[-1].event.details["previous_label"] == "UNCERTAIN"
    assert observations[0].researcher_label is IonLabel.SINGLE
    assert observations[0].label_status is LabelStatus.EXPERIMENTALLY_VERIFIED
    settings = ready.get_latest_parameters(attempt)
    readings = ready.get_latest_measurements(attempt)
    assert settings["trap_drive_amp"].value == 2 and readings["ablation_current"].value == 0
    simulation.database.close()
    simulation.database.open()
    assert ready.get_timeline(attempt) == timeline and ready.get_observations(attempt) == observations
    assert ready.get_latest_parameters(attempt) == settings
    assert ready.get_latest_measurements(attempt) == readings
    timeline[-1].event.details.clear()
    assert ready.get_timeline(attempt)[-1].event.details["previous_label"] == "UNCERTAIN"
