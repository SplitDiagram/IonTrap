"""Raw frame persistence in isolated experiment folders."""

from pathlib import Path

import numpy as np
import pytest

from src.database.experiment_database import ExperimentDatabase
from src.database.experiment_logger import ExperimentLogger
from src.database.experiment_reader import ExperimentReader
from src.database.observation_storage import ObservationStorage


@pytest.fixture
def storage(tmp_path):
    return ObservationStorage(tmp_path / "experiment")


@pytest.mark.parametrize("pixels", [
    np.arange(15, dtype=np.uint8).reshape(3, 5),
    np.array([[0, 255, 256, 4095, 65535]], dtype=np.uint16),
    np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
    np.arange(48, dtype=np.uint8).reshape(3, 4, 4),
    np.array([[-1.25, 0, 0.125]], dtype=np.float32),
    np.array([[0, 65535]], dtype=np.dtype("u2").newbyteorder("S")),
])
def test_round_trip_and_independence(storage, pixels):
    assert (storage.root_directory / "observations").is_dir()
    original = pixels.copy()
    path = storage.save("Frame01", pixels)
    assert path == "observations/Frame01.npy"
    assert not Path(path).is_absolute()
    pixels.fill(0)
    loaded = storage.load(path)
    assert loaded.dtype == original.dtype
    np.testing.assert_array_equal(loaded, original)
    loaded.fill(0)
    np.testing.assert_array_equal(storage.load(path), original)


def test_duplicate_cleanup_and_removal(storage):
    first = storage.save("A", np.ones((2, 3)))
    second = storage.save("B", np.zeros((2, 3)))
    assert first != second
    with pytest.raises(FileExistsError):
        storage.save("A", np.zeros((2, 3)))
    storage.remove(second)
    with pytest.raises(FileNotFoundError):
        storage.load(second)
    np.testing.assert_array_equal(storage.load(first), np.ones((2, 3)))


@pytest.mark.parametrize("identifier", ["", " ", "a/b", "../bad", "Δ", "frame.npy", "a-b"])
def test_invalid_identifier(storage, identifier):
    with pytest.raises(ValueError):
        storage.save(identifier, np.ones((2, 3)))


def test_non_string_identifier(storage):
    with pytest.raises(TypeError):
        storage.save(12, np.ones((2, 3)))


def test_load_and_remove_reject_invalid_paths(storage):
    path = storage.save("A", np.ones((2, 3)))
    for invalid in (str(storage.root_directory / path), "observations/../other.npy",
                    "../outside.npy", "observations/a.png", "observations/sub/a.npy"):
        for operation in (storage.load, storage.remove):
            with pytest.raises(ValueError):
                operation(invalid)
    assert (storage.root_directory / path).is_file()


@pytest.mark.parametrize("pixels", [
    np.empty((0, 3)), np.empty((3, 0, 4)), np.array(1), np.ones(2), np.ones((2, 2, 3, 1)),
    np.zeros((2, 2, 1)), np.zeros((2, 3, 2)), np.zeros((2, 3, 5)),
    np.array([[True]]), np.array([[object()]]), np.array([[1j]]),
    np.array([[np.nan]]), np.array([[np.inf]]), np.array([[-np.inf]]),
])
def test_invalid_pixels_on_save_and_load(storage, pixels):
    with pytest.raises(ValueError):
        storage.save("bad", pixels)
    path = "observations/bad.npy"
    assert not (storage.root_directory / path).exists()
    np.save(storage.root_directory / path, pixels)
    with pytest.raises(ValueError, match="allow_pickle=False" if pixels.dtype.hasobject else None):
        storage.load(path)


def test_partial_write_is_removed(storage, monkeypatch):
    def interrupted(stream, pixels, **kwargs):
        stream.write(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(np, "save", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        storage.save("partial", np.ones((2, 2)))
    assert not list((storage.root_directory / "observations").iterdir())


def test_move_complete_experiment(storage, tmp_path, capture):
    with ExperimentDatabase(storage.root_directory / "experiments.db") as database:
        logger = ExperimentLogger(database, storage)
        attempt = logger.start_attempt(logger.start_session("Demo", "SIMULATED"))
        key = logger.record_observation(attempt, "SETUP", capture)
        original = ExperimentReader(database).get_observation(key)
    moved = storage.root_directory.rename(tmp_path / "moved experiment")
    with ExperimentDatabase(moved / "experiments.db") as database:
        record = ExperimentReader(database).get_observation(key)
        assert record == original
        np.testing.assert_array_equal(ObservationStorage(moved).load(record.image_path), capture.pixels)
