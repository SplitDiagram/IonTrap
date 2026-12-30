"""Software-only state and output checks for the simulated trap controller."""

import ast
import inspect

import pytest

from src.hardware import simulated_trap_controller, trap_controller
from src.hardware.simulated_trap_controller import SimulatedTrapController


def settings(controller):
    return {
        "trap_drive_amp": controller.get_trap_drive(),
        "fdt_amplitude": controller.get_fdt_amplitude(),
        "ndt_amplitude": controller.get_ndt_amplitude(),
        "endcap_1": controller.get_endcap(1),
        "endcap_2": controller.get_endcap(2),
    }


def test_initial_settings_are_unknown():
    assert all(value is None for value in settings(SimulatedTrapController()).values())


@pytest.mark.parametrize("parameter_id,setter,args,label", [
    ("trap_drive_amp", "set_trap_drive", (), "Trap drive"),
    ("fdt_amplitude", "set_fdt_amplitude", (), "FDT"),
    ("ndt_amplitude", "set_ndt_amplitude", (), "NDT"),
    ("endcap_1", "set_endcap", (1,), "Endcap 1"),
    ("endcap_2", "set_endcap", (2,), "Endcap 2"),
])
def test_only_selected_setting_changes(parameter_id, setter, args, label, capsys):
    controller = SimulatedTrapController()
    other = SimulatedTrapController()
    controller.set_trap_drive(10.0)
    controller.set_fdt_amplitude(20.0)
    controller.set_ndt_amplitude(30.0)
    controller.set_endcap(1, 40.0)
    controller.set_endcap(2, 50.0)
    capsys.readouterr()
    expected = settings(controller)
    for value in (1.25, 0.0):
        getattr(controller, setter)(*args, value)
        output = capsys.readouterr().out
        assert "[SIMULATED]" in output and label in output and str(value) in output
        expected[parameter_id] = value
        assert settings(controller) == expected
        assert settings(other)[parameter_id] is None


@pytest.mark.parametrize("electrode", [-1, 0, 3, True, False, 1.0, 2.0, "1", None])
def test_invalid_endcap_preserves_settings(electrode):
    controller = SimulatedTrapController()
    controller.set_endcap(1, 1.25)
    controller.set_endcap(2, 2.5)
    before = settings(controller)
    with pytest.raises(ValueError):
        controller.set_endcap(electrode, 3.75)
    assert settings(controller) == before
    with pytest.raises(ValueError):
        controller.get_endcap(electrode)
    assert settings(controller) == before


def test_controller_modules_have_no_hardware_dependencies():
    for module in (trap_controller, simulated_trap_controller):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {"abc", "trap_controller"}
            elif isinstance(node, ast.Import):
                assert all(alias.name == "abc" for alias in node.names)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"open", "__import__"}
