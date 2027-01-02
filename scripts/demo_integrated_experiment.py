"""Run a persistent, fictional controller exercise with fixed synthetic playback."""

import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np

from src.automation.experiment_controller import ExperimentController
from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
from src.database.database_schema import REQUIRED_TABLES
from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.experiment_records import AttemptOutcome, IonLabel, ParameterSource, SessionMode
from src.database.observation_storage import ObservationStorage
from src.database.parameter_registry import ParameterRegistry
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.hardware.simulated_trap import AblationConfig, SimulatedTrapAdapter, SimulationApproval
from src.hardware.simulated_trap_controller import SimulatedTrapController
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.services.image_display_processor import ImageDisplayProcessor


ROOT = Path("data/processed/diagnostics/controller_integration")


def make_frames(directory):
    """Create six test patterns before any controls are used."""
    rows, columns = np.indices((64, 88))
    frames = {}
    for index in range(6):
        pixels = (200 + (rows + columns) % 17).astype(np.uint16)
        left = 10 + index * 11
        pixels[24:32, left:left + 8] = 3200
        name = f"frame_{index}.npy"
        frames[name] = pixels
        np.save(directory / name, pixels, allow_pickle=False)
    return frames


def exercise(database, storage, images):
    registry = ParameterRegistry(database)
    registry.register_many(DEFAULT_PARAMETERS)
    controls = SimulatedTrapController()
    controller = ExperimentController(
        trap=SimulatedTrapAdapter(), trap_controller=controls,
        camera=SimulatedCameraAdapter(images),
        logger=ExperimentLogger(database, storage), reader=ExperimentReader(database),
        registry=registry, preprocessing_config=PreprocessingConfig(output_size=(88, 64), signal_scale=4095),
        feature_config=FeatureExtractionConfig(),
    )
    session = controller.start_session("Demo operator", notes="All values and labels are fictional")
    links = {}
    try:
        controller.connect_camera()
        controller.connect_trap()
        first = controller.start_attempt("Loading and adjustment history")
        controller.configure_channels()
        controller.apply_idle_settings()
        controller.record_initial_parameters({"ablation_pulses": 10, "fdt_amplitude": 1.0})
        before = controller.capture_observation()
        controller.label_observation(before, IonLabel.NONE, notes="Fictional")
        controller.prepare_ablation(AblationConfig(pulse_count=10))
        loading = controller.execute_ablation(SimulationApproval("Demo operator", True))
        controller.record_ablation_current(1.25, notes="Fictional reading")
        loaded = controller.capture_after_observation(loading)
        links[loading] = (before, loaded)
        controller.label_observation(loaded, IonLabel.CLOUD, notes="Fictional")

        adjustment = controller.set_fdt_amplitude(2.0)
        selected = controller.capture_image()
        ImageDisplayProcessor.stretch(selected.pixels, 200, 3200)
        after = controller.capture_after_observation(adjustment, capture=selected)
        links[adjustment] = (loaded, after)
        controller.label_observation(after, IonLabel.MULTIPLE, notes="Fictional")
        controller.set_ndt_amplitude(3.0)
        controller.dismiss_pending_action("Deliberately skipped in demo")
        controller.end_attempt(AttemptOutcome.INCOMPLETE, notes="Skipped assessment")

        second = controller.start_attempt("Missing readback and unavailable analysis")
        controller.record_initial_parameters({"trap_drive_amp": 1.5})
        controller.set_analysis_roi((4, 4, 80, 56))
        baseline = controller.capture_observation()
        controller.label_observation(baseline, IonLabel.UNCERTAIN, notes="Fictional")
        with patch.object(controls, "get_trap_drive", return_value=None):
            unverified = controller.set_trap_drive(4.0)
        reviewed = controller.capture_after_observation(unverified)
        links[unverified] = (baseline, reviewed)
        controller.label_observation(reviewed, IonLabel.SINGLE, notes="Fictional visual estimate")
        controller.set_analysis_roi((0, 0, 100, 100))
        controller.capture_observation(notes="Deliberately out-of-frame analysis ROI")
        controller.end_attempt(AttemptOutcome.INCOMPLETE, notes="Readback unavailable")
        controller.end_session()
    finally:
        try:
            controller.disconnect_camera()
        finally:
            controller.disconnect_trap()
    return session, [first, second], links


def export_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            encoded = {}
            for key, value in row.items():
                if isinstance(value, (tuple, list, dict)):
                    value = json.dumps(value, allow_nan=False)
                elif hasattr(value, "isoformat"):
                    value = value.isoformat()
                elif hasattr(value, "value"):
                    value = value.value
                encoded[key] = value
            writer.writerow(encoded)


def inspect_history(reader, session_id, attempts, links, folder):
    session = reader.get_session(session_id)
    if session.mode is not SessionMode.SIMULATED or session.is_active:
        raise ValueError("Expected a closed simulated session")
    lines = ["# Simulated timeline", "", f"Session `{session_id}` · fictional settings and labels", ""]
    records, history = [], []
    assessed = {}
    actions = {}
    for number, attempt in enumerate(attempts, 1):
        outcome = reader.get_attempt(attempt).outcome
        lines.extend([f"## Attempt {number} · {outcome.value}", "", f"`{attempt}`", ""])
        timeline = reader.get_attempt_timeline(attempt)
        observations = reader.list_observations(attempt)
        by_event = {record.event_id: record for record in observations}
        events = {entry.event.event_id: entry.event for entry in timeline}
        records.extend(observations)
        for entry in timeline:
            event = entry.event
            lines.extend([f"### {event.sequence_number}. {event.event_type} · {event.status.value}",
                          "", f"{event.timestamp.isoformat()} · {event.phase.value} · `{event.event_id}`", ""])
            for name, key in [("Parent", event.parent_event_id), ("Before", event.before_observation_id),
                              ("After", event.after_observation_id)]:
                if key:
                    lines.append(f"- {name} `{key}`")
            if event.event_id in by_event:
                record = by_event[event.event_id]
                lines.append(f"- Observation `{record.observation_id}` · {record.source_id}")
            if event.details:
                lines.append(f"- Details `{json.dumps(event.details)}`")
            for parameter in entry.parameters:
                history.append(dict(attempt_id=attempt, sequence=event.sequence_number,
                                    parent_event_id=event.parent_event_id, **asdict(parameter)))
                lines.append(f"- {parameter.parameter_id} = {parameter.value} "
                             f"{parameter.unit or ''} ({parameter.source.value})")
            lines.append("")
            if event.event_type == "ACTION_ASSESSED":
                parent = events[event.parent_event_id]
                if parent.before_observation_id != event.before_observation_id:
                    raise ValueError("Assessment changed its before observation")
                assessed[parent.event_id] = (event.before_observation_id, event.after_observation_id)
            if event.event_type == "PARAMETER_ADJUSTMENT":
                result, = [child for child in timeline if child.event.parent_event_id == event.event_id
                           and child.event.event_type == "ACTION_RESULT"]
                request, = entry.parameters
                if request.source is not ParameterSource.REQUESTED:
                    raise ValueError("Incorrect request provenance")
                if result.event.status.value == "UNVERIFIED":
                    if result.parameters:
                        raise ValueError("Unexpected readback")
                else:
                    report, = result.parameters
                    if (report.source is not ParameterSource.SIMULATED
                            or report.parameter_id != request.parameter_id or report.value != request.value):
                        raise ValueError("Incorrect simulated readback")
                actions[request.parameter_id] = result.event.status.value
    if assessed != links or actions != {"fdt_amplitude": "REPORTED_COMPLETED",
                                       "ndt_amplitude": "REPORTED_COMPLETED", "trap_drive_amp": "UNVERIFIED"}:
        raise ValueError("Unexpected action history")
    if reader.get_latest_known_parameters(attempts[1])["trap_drive_amp"].value != 1.5:
        raise ValueError("Unverified request overwrote historical settings")
    if reader.get_latest_requested_parameters(attempts[1])["trap_drive_amp"].value != 4:
        raise ValueError("Missing requested value")
    (folder / "experiment_timeline.md").write_text("\n".join(lines), encoding="utf-8")
    export_rows(folder / "observations.csv", [asdict(record) for record in records])
    export_rows(folder / "parameter_history.csv", history)
    return records


def verify_images(storage, records, originals, links):
    folder = storage.root_directory
    paths = {file.relative_to(folder).as_posix() for file in (folder / "observations").glob("*.npy")}
    if paths != {record.image_path for record in records} or len(paths) != len(originals):
        raise ValueError("Missing or orphaned observation files")
    if [record.source_id for record in records] != list(originals):
        raise ValueError("Unexpected playback order")
    figure = Figure(figsize=(12, 7.5), layout="constrained")
    axes = figure.subplots(2, 3)
    figure.suptitle("Synthetic playback in capture order · fictional labels · action ID prefixes")
    for number, (axis, record) in enumerate(zip(axes.flat, records, strict=True), 1):
        pixels = storage.load(record.image_path)
        original = originals[record.source_id]
        np.testing.assert_array_equal(pixels, original)
        if pixels.shape != record.image_shape or str(pixels.dtype) != record.image_dtype or pixels.dtype != original.dtype:
            raise ValueError("Raw image metadata mismatch")
        if record.predicted_label is not None:
            raise ValueError("Unexpected prediction")
        if record.has_features:
            if len(record.features) != 13 or record.feature_version != "v1":
                raise ValueError("Unexpected feature schema")
        elif "analysis_failed" not in record.quality_flags:
            raise ValueError("Missing analysis status")
        references = []
        for action, (before, after) in links.items():
            if record.observation_id == before:
                references.append(f"Before {action[:8]}")
            if record.observation_id == after:
                references.append(f"After {action[:8]}")
        label = record.researcher_label.value if record.is_labelled else "Unreviewed"
        axis.imshow(ImageDisplayProcessor.stretch(pixels, 200, 3200), cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"{number}. {record.source_id} · {label}", fontsize=11)
        axis.set_xlabel(" · ".join(references) or "Standalone · analysis unavailable")
        axis.set_xticks([])
        axis.set_yticks([])
    if sum(record.has_features for record in records) != 5:
        raise ValueError("Unexpected feature count")
    figure.savefig(folder / "contact_sheet.png", dpi=140)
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
    print("SIMULATED ONLY. All settings, readings and labels are fictional.")
    with TemporaryDirectory(dir=folder) as temporary, ExperimentDatabase(path) as database:
        images = Path(temporary)
        originals = make_frames(images)
        session, attempts, links = exercise(database, storage, images)
    with ExperimentDatabase(path) as database:
        records = inspect_history(ExperimentReader(database), session, attempts, links, folder)
        with database.transaction() as connection:
            checks = [row[0] for row in connection.execute("PRAGMA integrity_check")]
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                      for table in REQUIRED_TABLES}
    if checks != ["ok"] or violations or counts["observations"] != len(records):
        raise ValueError("Database checks failed")
    verify_images(storage, records, originals, links)
    report = [
        "# Controller integration", "",
        "Two closed SIMULATED attempts. All settings, readings and researcher labels are fictional.",
        "Playback is fixed in advance. Adjustments have no effect on images.", "",
        "| Table | Rows |", "|---|---:|",
        *[f"| {name} | {count} |" for name, count in counts.items()], "",
        "SQLite integrity passed. Zero foreign-key violations and zero orphan images.",
        "All six uint16 originals matched in shape, dtype and value after reopening. Five have "
        "13-element v1 features. An intentionally invalid ROI left one raw frame with unavailable analysis.",
        "Three assessed interventions retained their before and after IDs. One assessment was skipped.",
        "Three adjustment requests produced two simulated readbacks. The third had unavailable "
        "readback. The requested 4.0 and last manual 1.5 remained separate. Neither verifies live state.",
        "", "[Full timeline](experiment_timeline.md) · [Observations](observations.csv) · "
        "[Parameters](parameter_history.csv)", "", "![Observation sequence](contact_sheet.png)",
    ]
    (folder / "controller_integration_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(counts)
    print("Images, features, action links, provenance and database integrity passed.")
    print(f"Outputs in {folder}")


if __name__ == "__main__":
    main()
