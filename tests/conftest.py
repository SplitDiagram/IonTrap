"""Shared setup for controller tests in automation and integration."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def simulation(tmp_path):
    import numpy as np

    from src.automation.experiment_controller import ExperimentController
    from src.classification_system.feature_extraction.feature_extraction_config import FeatureExtractionConfig
    from src.database.default_parameters import DEFAULT_PARAMETERS
    from src.database.experiment_database import ExperimentDatabase
    from src.database.experiment_logger import ExperimentLogger
    from src.database.experiment_reader import ExperimentReader
    from src.database.observation_storage import ObservationStorage
    from src.database.parameter_registry import ParameterRegistry
    from src.hardware.simulated_camera import SimulatedCameraAdapter
    from src.hardware.simulated_trap import SimulatedTrapAdapter
    from src.hardware.simulated_trap_controller import SimulatedTrapController
    from src.preprocessing.preprocessing_config import PreprocessingConfig

    images = tmp_path / "playback"
    images.mkdir()
    pixels = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    for index in range(3):
        np.save(images / f"{index}.npy", pixels + index * 100)
    storage = ObservationStorage(tmp_path)
    with ExperimentDatabase(tmp_path / "experiments.db") as database:
        registry = ParameterRegistry(database)
        registry.register_many(DEFAULT_PARAMETERS)
        components = dict(
            trap=SimulatedTrapAdapter(), trap_controller=SimulatedTrapController(),
            camera=SimulatedCameraAdapter(images, loop=True),
            logger=ExperimentLogger(database, storage), reader=ExperimentReader(database),
            registry=registry,
            preprocessing_config=PreprocessingConfig(output_size=(48, 32), signal_scale=4095),
            feature_config=FeatureExtractionConfig(),
        )
        yield SimpleNamespace(controller=ExperimentController(**components), components=components,
                              database=database, storage=storage, images=images, **components)


@pytest.fixture
def active(simulation):
    controller = simulation.controller
    controller.start_session("Synthetic operator")
    controller.start_attempt()
    controller.connect_trap()
    controller.connect_camera()
    return controller


@pytest.fixture
def ready(active):
    active.configure_channels()
    active.apply_idle_settings()
    return active
