
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.hardware.simulated_trap import (
    SimulatedTrapAdapter,
    AblationConfig,
    SimulationApproval,
)

from src.hardware.simulated_trap_controller import (
    SimulatedTrapController,
)

from src.hardware.simulated_camera import (
    SimulatedCameraAdapter,
)

from src.preprocessing.preprocessing_config import (
    PreprocessingConfig,
)

from src.classification_system.feature_extraction.feature_extraction_config import (
    FeatureExtractionConfig,
)

from src.services.image_display_processor import (
    ImageDisplayProcessor,
)

from src.database.experiment_database import (
    ExperimentDatabase,
)

from src.database.parameter_registry import (
    ParameterRegistry,
)

from src.database.default_parameters import (
    DEFAULT_PARAMETERS,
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
    ExperimentPhase,
    AttemptOutcome,
    IonLabel,
)

from src.automation.experiment_controller import (
    ExperimentController,
)


def create_demo_images(directory: Path) -> None:
    """Create synthetic images for camera playback."""

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    y, x = np.indices((80, 100))

    background = np.full(
        (80, 100),
        10,
        dtype=np.float64,
    )

    images = [
        background,

        background
        + 80 * np.exp(
            -((x - 50) ** 2 + (y - 40) ** 2) / 100
        ),

        background
        + 100 * np.exp(
            -((x - 45) ** 2 + (y - 40) ** 2) / 15
        )
        + 100 * np.exp(
            -((x - 55) ** 2 + (y - 40) ** 2) / 15
        ),

        background
        + 100 * np.exp(
            -((x - 50) ** 2 + (y - 40) ** 2) / 15
        ),
    ]

    for index, image in enumerate(images):

        pixels = np.clip(
            image,
            0,
            255,
        ).astype(np.uint8)

        np.save(
            directory / f"frame_{index:02d}.npy",
            pixels,
        )


def main():

    print("=" * 60)
    print("ION TRAP SYSTEM - COMPLETE BACKEND DEMO")
    print("SIMULATED EXPERIMENT ONLY")
    print("=" * 60)

    with TemporaryDirectory() as directory:

        root = Path(directory)

        image_directory = root / "camera_images"
        experiment_directory = root / "experiments"

        create_demo_images(image_directory)

        storage = ObservationStorage(
            experiment_directory
        )

        database_path = (
            experiment_directory / "experiments.db"
        )

        with ExperimentDatabase(database_path) as database:

            # --------------------------------------
            # 1. Assemble the existing components.
            # --------------------------------------

            registry = ParameterRegistry(database)

            registry.register_many(
                DEFAULT_PARAMETERS
            )

            logger = ExperimentLogger(
                database,
                observation_storage=storage,
            )

            reader = ExperimentReader(database)

            controller = ExperimentController(
                trap=SimulatedTrapAdapter(),

                trap_controller=SimulatedTrapController(),

                camera=SimulatedCameraAdapter(
                    image_directory=image_directory,
                    loop=True,
                ),

                logger=logger,
                reader=reader,
                registry=registry,

                preprocessing_config=PreprocessingConfig(
                    roi=None,
                    output_size=(160, 160),
                    intensity_mode="fixed",
                    black_level=0.0,
                    signal_scale=255.0,
                ),

                feature_config=FeatureExtractionConfig(),
            )

            # --------------------------------------
            # 2. Start the experiment.
            # --------------------------------------

            session_id = controller.start_session(
                operator="Demo Researcher",
                notes="Synthetic backend demonstration",
            )

            attempt_id = controller.start_attempt()

            try:

                # ----------------------------------
                # 3. Initialise simulated equipment.
                # ----------------------------------

                controller.connect_trap()
                controller.connect_camera()

                controller.configure_channels()
                controller.apply_idle_settings()

                # ----------------------------------
                # 4. Record initial conditions.
                # ----------------------------------

                # Fictional software-test values.
                controller.record_initial_parameters({
                    "ablation_pulses": 10,
                    "waveplate_angle": 2.0,
                })

                # ----------------------------------
                # 5. Capture the initial observation.
                # ----------------------------------

                initial_id = controller.capture_observation(
                    phase=ExperimentPhase.SETUP
                )

                controller.label_observation(
                    initial_id,
                    IonLabel.NONE,
                    notes="Fictional demonstration label",
                )

                # ----------------------------------
                # 6. Simulated loading workflow.
                # ----------------------------------

                controller.prepare_ablation(
                    AblationConfig(
                        pulse_count=10,
                    )
                )

                loading_id = controller.execute_ablation(
                    SimulationApproval(
                        operator="Demo Researcher",
                        approved=True,
                    )
                )

                controller.record_ablation_current(
                    current_na=12.5,
                    notes="Fictional current measurement",
                )

                loaded_id = (
                    controller.capture_after_observation(
                        loading_id
                    )
                )

                controller.label_observation(
                    loaded_id,
                    IonLabel.CLOUD,
                    notes="Fictional demonstration label",
                )

                # ----------------------------------
                # 7. Perform a simulated adjustment.
                # ----------------------------------

                action_id = controller.set_fdt_amplitude(
                    3.0
                )

                # Acquire a new raw frame, as the GUI
                # would do during its live preview.
                capture = controller.capture_image()

                original_pixels = capture.pixels.copy()

                display = ImageDisplayProcessor.stretch(
                    capture.pixels,
                    lower=5,
                    upper=90,
                )

                assert display.dtype == np.uint8

                after_id = (
                    controller.capture_after_observation(
                        action_id,
                        capture=capture,
                    )
                )

                controller.label_observation(
                    after_id,
                    IonLabel.MULTIPLE,
                    notes="Fictional demonstration label",
                )

                # ----------------------------------
                # 8. Perform another simulated adjustment.
                # ----------------------------------

                action_id = controller.set_trap_drive(
                    4.0
                )

                final_id = (
                    controller.capture_after_observation(
                        action_id
                    )
                )

                controller.label_observation(
                    final_id,
                    IonLabel.SINGLE,
                    notes="Fictional demonstration label",
                )

                # ----------------------------------
                # 9. Verify raw image preservation.
                # ----------------------------------

                saved = reader.get_observation(after_id)

                stored_pixels = storage.load(
                    saved.image_path
                )

                np.testing.assert_array_equal(
                    original_pixels,
                    stored_pixels,
                )

                print("\nRaw image preservation: PASS")

                # ----------------------------------
                # 10. Finish the experiment.
                # ----------------------------------

                controller.end_attempt(
                    AttemptOutcome.INCOMPLETE,
                    notes="Synthetic workflow completed",
                )

                controller.end_session()

            finally:

                try:
                    controller.disconnect_camera()

                finally:
                    controller.disconnect_trap()

            # --------------------------------------
            # 11. Inspect the complete history.
            # --------------------------------------

            print("\nEXPERIMENT TIMELINE")

            timeline = controller.get_timeline(
                attempt_id
            )

            for entry in timeline:

                event = entry.event

                print(
                    f"\n{event.sequence_number:02d} | "
                    f"{event.event_type} | "
                    f"{event.status.value}"
                )

                for parameter in entry.parameters:

                    print(
                        f"   {parameter.parameter_id}: "
                        f"{parameter.value} "
                        f"[{parameter.source.value}]"
                    )

                if event.before_observation_id:

                    print(
                        "   Before:",
                        event.before_observation_id[:8],
                    )

                if event.after_observation_id:

                    print(
                        "   After:",
                        event.after_observation_id[:8],
                    )

            print("\nOBSERVATIONS")

            observations = controller.get_observations(
                attempt_id
            )

            for observation in observations:

                print(
                    observation.source_id,
                    observation.researcher_label,
                    "features:",
                    (
                        len(observation.features)
                        if observation.features is not None
                        else "unavailable"
                    ),
                )

            print("\nLATEST REPORTED PARAMETERS")

            for parameter in controller.get_latest_parameters(
                attempt_id
            ).values():

                print(
                    f"{parameter.parameter_id}: "
                    f"{parameter.value} "
                    f"[{parameter.source.value}]"
                )

            print("\nLATEST MEASUREMENTS")

            for parameter in controller.get_latest_measurements(
                attempt_id
            ).values():

                print(
                    f"{parameter.parameter_id}: "
                    f"{parameter.value} {parameter.unit}"
                )

            assert len(observations) == 4

            assert not reader.get_attempt(
                attempt_id
            ).is_active

            assert not reader.get_session(
                session_id
            ).is_active

            with database.transaction() as connection:

                integrity = connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]

                violations = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()

            assert integrity == "ok"
            assert not violations

            print("\nSQLite integrity: PASS")
            print("Foreign-key violations: 0")

        # ------------------------------------------
        # 12. Verify database persistence.
        # ------------------------------------------

        with ExperimentDatabase(database_path) as database:

            reader = ExperimentReader(database)

            observations = reader.list_observations(
                attempt_id
            )

            assert len(observations) == 4

            for observation in observations:

                pixels = storage.load(
                    observation.image_path
                )

                assert pixels.shape == observation.image_shape

            print("\nPersistence verification: PASS")

    print("\nComplete backend demonstration finished.")


if __name__ == "__main__":
    main()
