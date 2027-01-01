
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.hardware.simulated_camera import (
    SimulatedCameraAdapter,
)

from src.services.vision_service import VisionService

from src.preprocessing.preprocessing_config import (
    PreprocessingConfig,
)

from src.preprocessing.image_preprocessor import (
    ImagePreprocessor,
)

from src.classification_system.feature_extraction.feature_extraction_config import (
    FeatureExtractionConfig,
)

from src.classification_system.feature_extraction.image_feature_extractor import (
    ImageFeatureExtractor,
)

from src.database.experiment_database import (
    ExperimentDatabase,
)

from src.database.experiment_logger import (
    ExperimentLogger,
)

from src.database.experiment_reader import (
    ExperimentReader,
)

from src.database.observation_storage import (
    ObservationStorage,
)

from src.database.experiment_records import (
    SessionMode,
    AttemptOutcome,
    ExperimentPhase,
    EventStatus,
    IonLabel,
    LabelStatus,
)


def main():

    print("=" * 55)
    print("ION TRAP SYSTEM - OBSERVATION DEMO")
    print("Synthetic software test only")
    print("=" * 55)

    with TemporaryDirectory() as directory:

        root = Path(directory)

        image_directory = root / "synthetic_images"

        image_directory.mkdir()

        experiment_directory = root / "experiments"

        database_path = (
            experiment_directory / "experiments.db"
        )

        # ------------------------------------------
        # 1. Generate two fictional camera images.
        # ------------------------------------------

        y, x = np.indices((80, 100))

        before_pixels = np.full(
            (80, 100),
            10,
            dtype=np.uint8,
        )

        after_pixels = (
            10 + 100 * np.exp(
                -(
                    (x - 50) ** 2
                    + (y - 40) ** 2
                ) / 30
            )
        ).astype(np.uint8)

        np.save(
            image_directory / "01_before.npy",
            before_pixels,
        )

        np.save(
            image_directory / "02_after.npy",
            after_pixels,
        )

        # ------------------------------------------
        # 2. Initialise the camera and vision service.
        # ------------------------------------------

        camera = SimulatedCameraAdapter(
            image_directory=image_directory,
        )

        camera.connect()

        try:

            before_capture = camera.capture_image()

            after_capture = camera.capture_image()

        finally:

            camera.disconnect()

        preprocessing_config = PreprocessingConfig(
            roi=None,
            output_size=(160, 160),
            intensity_mode="fixed",
            black_level=0.0,
            signal_scale=255.0,
        )

        feature_config = FeatureExtractionConfig()

        vision = VisionService(
            preprocessor=ImagePreprocessor(
                preprocessing_config
            ),
            feature_extractor=ImageFeatureExtractor(
                feature_config
            ),
        )

        analysis_config = {
            "preprocessing":
                asdict(preprocessing_config),

            "feature_extraction":
                asdict(feature_config),
        }

        before_features = vision.analyze(
            before_capture
        )

        after_features = vision.analyze(
            after_capture
        )

        # ------------------------------------------
        # 3. Start an experiment.
        # ------------------------------------------

        storage = ObservationStorage(
            experiment_directory
        )

        with ExperimentDatabase(database_path) as database:

            logger = ExperimentLogger(
                database,
                observation_storage=storage,
            )

            reader = ExperimentReader(database)

            session_id = logger.start_session(
                operator="Demo Researcher",
                mode=SessionMode.SIMULATED,
            )

            attempt_id = logger.start_attempt(
                session_id
            )

            # --------------------------------------
            # 4. Record the before observation.
            # --------------------------------------

            before_id = logger.record_observation(
                attempt_id=attempt_id,
                phase=ExperimentPhase.SETUP,
                capture=before_capture,
                features=before_features,
                analysis_config=analysis_config,
            )

            logger.label_observation(
                before_id,
                label=IonLabel.NONE,
                notes="Fictional demonstration label",
            )

            print("\nBefore observation saved")

            # --------------------------------------
            # 5. Record a fictional intervention.
            # --------------------------------------

            action_id = logger.record_event(
                attempt_id=attempt_id,
                phase=ExperimentPhase.ISOLATION,
                event_type="DEMO_ACTION",
                status=EventStatus.COMPLETED,
                before_observation_id=before_id,
                details={
                    "simulated": True,
                    "hardware_access": False,
                },
            )

            # --------------------------------------
            # 6. Record the after observation.
            # --------------------------------------

            after_id = logger.record_observation(
                attempt_id=attempt_id,
                phase=ExperimentPhase.ISOLATION,
                capture=after_capture,
                features=after_features,
                analysis_config=analysis_config,
                parent_event_id=action_id,
            )

            logger.label_observation(
                after_id,
                label=IonLabel.UNCERTAIN,
                notes="Fictional demonstration label",
            )

            print("After observation saved")

            # --------------------------------------
            # 7. Link the observations to the action.
            # --------------------------------------

            logger.record_event(
                attempt_id=attempt_id,
                phase=ExperimentPhase.ASSESSMENT,
                event_type="DEMO_ACTION_ASSESSED",
                status=EventStatus.COMPLETED,
                parent_event_id=action_id,
                before_observation_id=before_id,
                after_observation_id=after_id,
                details={
                    "synthetic": True,
                },
            )

            # --------------------------------------
            # 8. End the experiment.
            # --------------------------------------

            logger.end_attempt(
                attempt_id,
                outcome=AttemptOutcome.INCOMPLETE,
            )

            logger.end_session(session_id)

            # --------------------------------------
            # 9. Demonstrate retrospective labelling.
            # --------------------------------------

            logger.label_observation(
                after_id,
                label=IonLabel.SINGLE,
                label_status=LabelStatus.VISUAL_ESTIMATE,
                notes="Revised fictional demonstration label",
            )

            # --------------------------------------
            # 10. Retrieve and verify observations.
            # --------------------------------------

            observations = reader.list_observations(
                attempt_id
            )

            print("\nSAVED OBSERVATIONS")

            for observation in observations:

                pixels = storage.load(
                    observation.image_path
                )

                print(
                    "\nSource:",
                    observation.source_id,
                )

                print(
                    "Shape:",
                    pixels.shape,
                )

                print(
                    "Data type:",
                    pixels.dtype,
                )

                print(
                    "Researcher label:",
                    observation.researcher_label,
                )

                print(
                    "Feature count:",
                    len(observation.features),
                )

                print(
                    "Predicted label:",
                    observation.predicted_label,
                )

            np.testing.assert_array_equal(
                storage.load(
                    observations[0].image_path
                ),
                before_pixels,
            )

            np.testing.assert_array_equal(
                storage.load(
                    observations[1].image_path
                ),
                after_pixels,
            )

            print("\nOriginal image preservation: PASS")

            print("\nEXPERIMENT TIMELINE")

            for entry in reader.get_attempt_timeline(
                attempt_id
            ):

                event = entry.event

                print(
                    f"{event.sequence_number:02d} | "
                    f"{event.event_type}"
                )

        # ------------------------------------------
        # 11. Verify persistence after reopening.
        # ------------------------------------------

        with ExperimentDatabase(database_path) as database:

            reader = ExperimentReader(database)

            observations = reader.list_observations(
                attempt_id
            )

            assert len(observations) == 2

            assert (
                observations[1].researcher_label
                == IonLabel.SINGLE
            )

            assert len(observations[1].features) == 13

            print("\nDatabase persistence: PASS")

    print("\nObservation demonstration complete.")


if __name__ == "__main__":
    main()
