"""Contract and registry checks for the application-level trap controls."""

import pytest

from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.parameter_definition import ParameterDataType, ParameterRole
from src.database.parameter_registry import ParameterRegistry
from src.hardware.simulated_trap_controller import SimulatedTrapController
from src.hardware.trap_controller import TrapController


METHODS = {
    "set_trap_drive", "get_trap_drive",
    "set_fdt_amplitude", "get_fdt_amplitude",
    "set_ndt_amplitude", "get_ndt_amplitude",
    "set_endcap", "get_endcap",
}


def test_abstract_interface():
    assert TrapController.__abstractmethods__ == METHODS
    with pytest.raises(TypeError):
        TrapController()


def test_incomplete_controller_is_abstract():
    class IncompleteController(TrapController):
        def get_trap_drive(self):
            return None

    with pytest.raises(TypeError):
        IncompleteController()


def test_simulator_implements_all_controls():
    controller = SimulatedTrapController()
    assert isinstance(controller, TrapController)
    assert not SimulatedTrapController.__abstractmethods__
    for method in METHODS:
        assert callable(getattr(controller, method))


def test_registered_controls_accept_numeric_values():
    with ExperimentDatabase(":memory:") as database:
        registry = ParameterRegistry(database)
        registry.register_many(DEFAULT_PARAMETERS)
        for parameter_id in ("trap_drive_amp", "fdt_amplitude", "ndt_amplitude",
                             "endcap_1", "endcap_2"):
            definition = registry.get(parameter_id)
            assert definition.role is ParameterRole.CONTROL
            assert definition.data_type is ParameterDataType.FLOAT
            assert registry.validate_value(parameter_id, 1.25) == 1.25
