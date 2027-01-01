"""Create a portable, synthetic observation experiment using the public interfaces."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
from matplotlib.figure import Figure

from scripts.inspect_database import integrity, read_only
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.classification_system.feature_extraction.image_feature_extractor import ImageFeatureExtractor
from src.database.database_schema import REQUIRED_TABLES
from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.experiment_records import IonLabel, LabelStatus, ParameterEntry, ParameterSource, SessionMode
from src.database.observation_storage import ObservationStorage
from src.database.parameter_registry import ParameterRegistry
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.hardware.simulated_trap_controller import SimulatedTrapController
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.services.image_display_processor import ImageDisplayProcessor
from src.services.vision_service import VisionService


ROOT = Path("data/processed/diagnostics/observations")
CONTROL = "trap_drive_amp"


def make_playback(directory):
    """Fixed patterns independent of the simulated controller."""
    rows, columns = np.indices((48, 64))
    baseline = (300 + (3 * rows + columns) % 31).astype(np.uint16)
    for index, name in enumerate(("before", "after", "unavailable"), start=1):
        pixels = baseline.copy()
        pixels[18:24, 12 * index:12 * index + 6] = 2700
        np.save(directory / f"{index}_{name}.npy", pixels, allow_pickle=False)


def run_experiment(database, storage, camera):
    logger = ExperimentLogger(database, storage)
    session = logger.start_session("Demo operator", SessionMode.SIMULATED, "Fictional playback")
    attempt = logger.start_attempt(session, notes="Verify storage and review workflow")
    registry = ParameterRegistry(database)
    registry.register_many(DEFAULT_PARAMETERS)
    trap = SimulatedTrapController()
    trap.set_trap_drive(1.0)
    logger.record_parameters(attempt, "SETUP", [
        ParameterEntry(CONTROL, trap.get_trap_drive(), ParameterSource.SIMULATED),
        ParameterEntry("fdt_amplitude", 2.0, ParameterSource.SIMULATED),
    ])

    preprocessing = PreprocessingConfig(roi=(4, 4, 56, 40), output_size=(56, 40), signal_scale=4095)
    extraction = FeatureExtractionConfig()
    vision = VisionService(ImagePreprocessor(preprocessing), ImageFeatureExtractor(extraction))
    config = {"preprocessing": asdict(preprocessing), "feature_extraction": asdict(extraction)}
    expected = {}

    def observe(phase, parent=None, error=None):
        capture = camera.capture_image()
        original = capture.pixels.copy()
        features = None
        vector = None
        if error is None:
            features = vision.analyze(capture)
            vector = features.to_vector()
            displays = [ImageDisplayProcessor.stretch(capture.pixels, low, high)
                        for low, high in [(0, 4095), (300, 2800), (250, 800)]]
            if any(np.array_equal(displays[0], image) for image in displays[1:]):
                raise ValueError("Expected distinct display renderings")
            np.testing.assert_array_equal(vector, vision.analyze(capture).to_vector())
        np.testing.assert_array_equal(original, capture.pixels)
        key = logger.record_observation(
            attempt, phase, capture, features=features, roi=preprocessing.roi,
            analysis_config=config, parent_event_id=parent, analysis_error=error,
        )
        expected[key] = (original, capture, vector)
        return key

    before = observe("SETUP")
    logger.label_observation(before, IonLabel.UNCERTAIN, notes="Fictional initial review")
    request = registry.validate_value(CONTROL, 3.0)
    action = logger.record_event(
        attempt, "ISOLATION", "DEMO_ADJUSTMENT", "REQUESTED", before_observation_id=before,
        parameters=[ParameterEntry(CONTROL, request, ParameterSource.REQUESTED)],
    )
    trap.set_trap_drive(request)
    logger.record_event(
        attempt, "ISOLATION", "DEMO_ADJUSTMENT", "REPORTED_COMPLETED", parent_event_id=action,
        parameters=[ParameterEntry(CONTROL, trap.get_trap_drive(), ParameterSource.REPORTED_APPLIED)],
    )
    after = observe("ISOLATION", parent=action)
    logger.label_observation(after, IonLabel.SINGLE, notes="Fictional visual estimate")
    logger.record_event(attempt, "ASSESSMENT", "DEMO_COMPARISON", "COMPLETED",
                        parent_event_id=action, before_observation_id=before, after_observation_id=after,
                        details={"note": "Playback order only. No causal inference."})
    second = logger.record_event(attempt, "ASSESSMENT", "DEMO_RECHECK", "UNVERIFIED")
    observe("ASSESSMENT", parent=second, error="Synthetic analysis failure")
    logger.end_attempt(attempt, "INCOMPLETE", notes="Synthetic review exercise complete")
    logger.end_session(session)
    logger.label_observation(after, IonLabel.UNCERTAIN, labelled_by="Demo reviewer",
                             notes="Retrospective fictional revision")
    return session, attempt, expected


def export_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(records[0])))
        writer.writeheader()
        for record in records:
            row = asdict(record)
            for key, value in row.items():
                if isinstance(value, (dict, list, tuple)):
                    row[key] = json.dumps(value, allow_nan=False)
                elif hasattr(value, "isoformat"):
                    row[key] = value.isoformat()
                elif hasattr(value, "value"):
                    row[key] = value.value
            writer.writerow(row)


def write_timeline(folder, session, attempt, timeline):
    lines = ["# Fictional experiment timeline", "",
             f"SIMULATED session `{session.session_id}` · attempt `{attempt.attempt_id}`", "",
             "Each image comes from fixed playback. No setting caused a frame or label.", ""]
    for entry in timeline:
        event = entry.event
        lines.extend([f"## {event.sequence_number}. {event.event_type} · {event.status.value}", "",
                      f"{event.timestamp.isoformat()} · {event.phase.value} · `{event.event_id}`", ""])
        for name, key in [("Parent", event.parent_event_id), ("Before", event.before_observation_id),
                          ("After", event.after_observation_id)]:
            if key:
                lines.append(f"- {name} `{key}`")
        for item in entry.parameters:
            lines.append(f"- {item.parameter_id} = {item.value} ({item.source.value})")
        if event.details:
            lines.append(f"- Details `{json.dumps(event.details)}`")
        if event.event_type == "ATTEMPT_ENDED":
            lines.extend(["", "**Experimental operations ended. Later events are retrospective.**"])
        lines.append("")
    lines.append(f"Attempt outcome **{attempt.outcome.value}**. Session closed {session.ended_at.isoformat()}.")
    (folder / "experiment_timeline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_and_plot(storage, records, expected):
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    axes = figure.subplots(1, 2)
    for index, record in enumerate(records):
        pixels = storage.load(record.image_path)
        original, capture, vector = expected[record.observation_id]
        np.testing.assert_array_equal(pixels, original)
        if pixels.dtype != original.dtype or str(pixels.dtype) != record.image_dtype or pixels.shape != record.image_shape:
            raise ValueError("Stored array metadata mismatch")
        if (record.camera_metadata != capture.metadata or record.captured_at != capture.captured_at
                or record.source_id != capture.source_id or record.predicted_label is not None):
            raise ValueError("Capture metadata mismatch")
        if vector is None:
            if record.has_features or "analysis_failed" not in record.quality_flags:
                raise ValueError("Expected an explicit analysis failure")
            continue
        stored = tuple(None if np.isnan(value) else float(value) for value in vector)
        if record.features != stored or len(stored) != 13 or record.feature_version != "v1":
            raise ValueError("Persisted feature vector mismatch")
        axis = axes[index]
        axis.imshow(ImageDisplayProcessor.stretch(pixels, 300, 2800), cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"{record.source_id} · {record.researcher_label.value}")
        axis.set_axis_off()
    figure.suptitle("Fictional playback · latest manual labels · display only")
    figure.savefig(storage.root_directory / "before_after.png", dpi=140)
    figure.clear()


def main():
    try:
        ROOT.mkdir(parents=True)
        folder = ROOT
    except FileExistsError:
        folder = Path(mkdtemp(prefix="run_", dir=ROOT))
    path = folder / "experiments.db"
    path.touch(exist_ok=False)
    storage = ObservationStorage(folder)
    with TemporaryDirectory(dir=folder) as temporary, ExperimentDatabase(path) as database:
        make_playback(Path(temporary))
        camera = SimulatedCameraAdapter(temporary)
        camera.connect()
        try:
            session_id, attempt_id, expected = run_experiment(database, storage, camera)
        finally:
            camera.disconnect()

    with ExperimentDatabase(path) as database:
        reader = ExperimentReader(database)
        session = reader.get_session(session_id)
        attempt = reader.get_attempt(attempt_id)
        records = reader.list_observations(attempt_id)
        timeline = reader.get_attempt_timeline(attempt_id)
        history = reader.get_parameter_history(attempt_id)
    if [record.observation_id for record in records] != list(expected):
        raise ValueError("Missing or reordered observation")
    before, after, unavailable = records
    events = [item.event for item in timeline]
    comparison, = [event for event in events if event.event_type == "DEMO_COMPARISON"]
    revision = events[-1]
    if (session.mode is not SessionMode.SIMULATED or session.is_active or attempt.is_active
            or comparison.before_observation_id != before.observation_id
            or comparison.after_observation_id != after.observation_id
            or events[-2].event_type != "ATTEMPT_ENDED"
            or revision.event_type != "OBSERVATION_LABELLED"
            or revision.parent_event_id != after.event_id
            or revision.details["previous_label"] != "SINGLE"
            or after.researcher_label is not IonLabel.UNCERTAIN
            or after.label_status is not LabelStatus.VISUAL_ESTIMATE or unavailable.is_labelled):
        raise ValueError("Unexpected relationships or annotation history")
    verify_and_plot(storage, records, expected)
    export_csv(folder / "observations.csv", records)
    export_csv(folder / "parameter_history.csv", history)
    write_timeline(folder, session, attempt, timeline)
    with read_only(path) as connection:
        checks, violations = integrity(connection)
        counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in REQUIRED_TABLES}
        referenced = {row[0] for row in connection.execute("SELECT image_path FROM observations")}
    files = {file.relative_to(folder).as_posix() for file in (folder / "observations").glob("*.npy")}
    orphans = sorted(files - referenced)
    report = [
        "# Synthetic observation experiment", "",
        "Fixed file playback, arbitrary simulated controls and fictional labels. No hardware or predictions.",
        "", "| Table | Rows |", "|---|---:|",
        *[f"| {table} | {count} |" for table, count in counts.items()], "",
        f"SQLite checks {checks}. Foreign-key violations {len(violations)}. Orphan files {orphans}.",
        f"All {len(records)} originals matched after reopening, including shape, dtype and metadata.",
        "Two 13-value vectors matched the original analyses across three display stretches.",
        "The third capture survived a synthetic analysis failure and remains unreviewed.",
        "The comparison links the before and after records. The after label changed from SINGLE "
        "to UNCERTAIN after closure. See [timeline](experiment_timeline.md).", "",
        "![Stored before and after images](before_after.png)", "",
        "## Reproduction and interpretation", "",
        "Keep experiments.db and observations/ together. Paths are relative to this folder.",
        "The 16-bit test arrays use a fictional scale of 4095. The CSV records both analysis configurations.",
        "Use the same capture, ROI and configuration snapshot for analysis and recording. A repeated "
        "source filename does not prove that features belong to a particular frame.",
        "Use dedicated capture and labelling methods. Generic event names alone cannot establish "
        "that a file or label exists. ATTEMPT_ENDED ends operations. Review events may follow.",
        "SQLite rolls back related rows on ordinary write failures. File cleanup is separate and "
        "can fail or be interrupted. Reconcile paths and files after unexpected shutdowns.",
    ]
    (folder / "observation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved {folder}")
    print(counts)
    print(f"Integrity {checks}, foreign-key violations {len(violations)}, orphan files {orphans}")
    if checks != ["ok"] or violations or files != referenced:
        raise ValueError("Database or image inventory check failed")


if __name__ == "__main__":
    main()
