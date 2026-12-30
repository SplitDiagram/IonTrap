"""Controller contracts exercised with simulators and interface-only test doubles."""

import ast
from copy import deepcopy
from datetime import datetime, timezone
import inspect
from types import SimpleNamespace
from unittest.mock import call, create_autospec, patch

import numpy as np
import pytest

from src.automation import experiment_controller, experiment_state
from src.automation.experiment_controller import ExperimentController
from src.automation.experiment_state import ExperimentEvent, ExperimentState
from src.hardware.camera_adapter import CameraAdapter, CameraCapture
from src.hardware.simulated_camera import SimulatedCameraAdapter
from src.hardware.simulated_trap import AblationConfig, SimulatedTrapAdapter, SimulationApproval
from src.hardware.trap_adapter import TrapAdapter


CONFIG = AblationConfig(pulse_count=25)
APPROVAL = SimulationApproval(operator="tester", approved=True)
TRAP_STEPS = [
    ("connect_trap", "connect", ()),
    ("configure_channels", "configure_channels", ()),
    ("apply_idle_settings", "apply_idle_settings", ()),
    ("prepare_ablation", "prepare_ablation", (CONFIG,)),
    ("execute_ablation", "execute_ablation", (APPROVAL,)),
]


@pytest.fixture
def simulation(tmp_path):
    trap = SimulatedTrapAdapter()
    camera = SimulatedCameraAdapter(tmp_path)
    return ExperimentController(trap, camera), trap, camera


@pytest.fixture
def doubles():
    trap = create_autospec(TrapAdapter, instance=True, spec_set=True)
    camera = create_autospec(CameraAdapter, instance=True, spec_set=True)
    return ExperimentController(trap, camera), trap, camera


def setup_idle(controller):
    controller.connect_trap()
    controller.configure_channels()
    controller.apply_idle_settings()


def test_initial_state(simulation):
    controller, trap, camera = simulation
    assert controller.state is ExperimentState.DISCONNECTED
    assert not controller.camera_connected
    with pytest.raises(RuntimeError, match="not connected"):
        camera.capture_image()
    assert controller.events == ()
    assert trap.events == []


@pytest.mark.parametrize("invalid", [None, object()])
def test_invalid_dependencies_are_rejected(simulation, invalid):
    _, trap, camera = simulation
    with pytest.raises(TypeError, match="TrapAdapter"):
        ExperimentController(invalid, camera)
    with pytest.raises(TypeError, match="CameraAdapter"):
        ExperimentController(trap, invalid)


def test_simulated_workflow_and_event_sequence(simulation, tmp_path):
    controller, trap, camera = simulation
    pixels = np.array([[0, 256, 65535], [42, 1, 1024]], dtype=np.uint16)
    np.save(tmp_path / "raw.npy", pixels)

    controller.connect_camera()
    assert controller.camera_connected
    assert controller.state is ExperimentState.DISCONNECTED
    controller.connect_trap()
    assert controller.state is ExperimentState.CONNECTED
    controller.configure_channels()
    assert controller.state is ExperimentState.CHANNELS_CONFIGURED
    controller.apply_idle_settings()
    assert controller.state is ExperimentState.IDLE_READY
    controller.prepare_ablation(CONFIG)
    assert controller.state is ExperimentState.ABLATION_PREPARED
    assert trap.prepared_ablation is CONFIG
    assert not any(event["action"] == "execute_ablation" for event in trap.events)
    controller.execute_ablation(APPROVAL)
    assert controller.state is ExperimentState.IDLE_READY
    assert trap.prepared_ablation is None
    # The only frame must still be available after trap setup and execution.
    capture = controller.capture_image()
    assert isinstance(capture, CameraCapture)
    assert capture.source_id == "raw.npy"
    assert capture.captured_at.utcoffset() is not None
    assert capture.pixels.dtype == pixels.dtype
    np.testing.assert_array_equal(capture.pixels, pixels)
    with pytest.raises(StopIteration):
        camera.capture_image()
    assert controller.state is ExperimentState.IDLE_READY
    controller.disconnect_trap()
    assert controller.state is ExperimentState.DISCONNECTED
    assert controller.camera_connected
    controller.disconnect_camera()
    assert not controller.camera_connected

    history = controller.events
    assert all(isinstance(event, ExperimentEvent) and event.success is True
               and event.timestamp.utcoffset() is not None for event in history)
    assert [(event.action, event.details) for event in history] == [
        ("connect_camera", {}), ("connect_trap", {}), ("configure_channels", {}),
        ("apply_idle_settings", {}), ("prepare_ablation", {"pulse_count": 25}),
        ("execute_ablation", {"operator": "tester"}),
        ("capture_image", {"source_id": "raw.npy", "image_shape": (2, 3),
                           "captured_at": capture.captured_at.isoformat()}),
        ("disconnect_trap", {}), ("disconnect_camera", {}),
    ]


def test_repeated_simulations_require_fresh_preparation(simulation):
    controller, trap, _ = simulation
    for _ in range(2):
        setup_idle(controller)
        for count in (10, 20):
            controller.prepare_ablation(AblationConfig(count))
            controller.execute_ablation(APPROVAL)
            with pytest.raises(RuntimeError):
                controller.execute_ablation(APPROVAL)
            assert controller.state is ExperimentState.IDLE_READY
        controller.disconnect_trap()
    assert [event["pulse_count"] for event in trap.events
            if event["action"] == "execute_ablation"] == [10, 20, 10, 20]


def test_interface_only_adapters_receive_exact_objects_and_no_extra_commands(doubles):
    controller, trap, camera = doubles
    config = SimpleNamespace(pulse_count=15)
    approval = SimpleNamespace(operator="mock", approved=True)
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    frame = CameraCapture(pixels.copy(), "mock", datetime(2026, 1, 2, tzinfo=timezone.utc))
    camera.capture_image.return_value = frame

    with (
        patch("builtins.open", side_effect=AssertionError("unexpected file access")),
        patch("os.open", side_effect=AssertionError("unexpected device access")),
        patch("socket.socket", side_effect=AssertionError("unexpected connection")),
        patch("ctypes.CDLL", side_effect=AssertionError("unexpected SDK access")),
    ):
        setup_idle(controller)
        controller.prepare_ablation(config)
        trap.execute_ablation.assert_not_called()
        controller.execute_ablation(approval)
        controller.connect_camera()
        assert controller.capture_image() is frame
        controller.disconnect_camera()
        controller.disconnect_trap()

    np.testing.assert_array_equal(frame.pixels, pixels)
    assert trap.prepare_ablation.call_args.args[0] is config
    assert trap.execute_ablation.call_args.args[0] is approval
    assert trap.method_calls == [
        call.connect(), call.configure_channels(), call.apply_idle_settings(),
        call.prepare_ablation(config), call.execute_ablation(approval), call.disconnect(),
    ]
    assert camera.method_calls == [call.connect(), call.capture_image(), call.disconnect()]


def test_orchestration_has_no_driver_classifier_or_simulator_imports():
    allowed = {"dataclasses", "datetime", "enum", "typing", "experiment_state",
               "src.hardware.camera_adapter", "src.hardware.trap_adapter"}
    for module in (experiment_controller, experiment_state):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.ImportFrom):
                assert node.module in allowed
            elif isinstance(node, ast.Import):
                assert all(alias.name in allowed for alias in node.names)


def test_wrong_order_is_blocked_before_delegation(doubles):
    controller, trap, camera = doubles
    for next_step, _, arguments in TRAP_STEPS:
        state = controller.state
        calls = list(trap.method_calls)
        for operation, _, params in TRAP_STEPS:
            if operation != next_step:
                with pytest.raises(RuntimeError):
                    getattr(controller, operation)(*params)
                assert controller.state is state
                assert trap.method_calls == calls
        getattr(controller, next_step)(*arguments)
    with pytest.raises(RuntimeError):
        controller.capture_image()
    assert camera.method_calls == []


@pytest.mark.parametrize("approval", [
    None, object(), SimulationApproval("tester", False),
    SimpleNamespace(approved=1, operator="tester"),
    SimpleNamespace(approved=True), SimpleNamespace(operator="tester"),
    SimpleNamespace(approved=True, operator=123),
    SimpleNamespace(approved=True, operator="  "),
])
def test_invalid_approval_never_reaches_adapter(doubles, approval):
    controller, trap, _ = doubles
    setup_idle(controller)
    controller.prepare_ablation(CONFIG)
    with pytest.raises(PermissionError):
        controller.execute_ablation(approval)
    trap.execute_ablation.assert_not_called()
    assert controller.state is ExperimentState.ABLATION_PREPARED
    event = controller.events[-1]
    assert event.action == "execute_ablation" and event.success is False
    assert event.details == {"reason": "approval_not_granted"}
    assert event.timestamp.utcoffset() is not None


def test_missing_approval_argument_cannot_start_execution(doubles):
    controller, trap, _ = doubles
    setup_idle(controller)
    controller.prepare_ablation(CONFIG)
    with pytest.raises(TypeError):
        controller.execute_ablation()
    trap.execute_ablation.assert_not_called()
    assert controller.state is ExperimentState.ABLATION_PREPARED


def test_simulator_independently_rejects_unrecognised_approval(simulation):
    controller, trap, _ = simulation
    setup_idle(controller)
    controller.prepare_ablation(CONFIG)
    before = trap.events
    with pytest.raises(PermissionError):
        trap.execute_ablation(SimulationApproval("tester", False))
    with pytest.raises(TypeError, match="SimulationApproval"):
        controller.execute_ablation(SimpleNamespace(approved=True, operator="tester"))
    assert trap.events == before
    assert trap.prepared_ablation is CONFIG
    assert controller.state is ExperimentState.FAULT
    assert controller.events[-1].success is False
    controller.disconnect_trap()
    assert trap.prepared_ablation is None
    assert controller.state is ExperimentState.DISCONNECTED


@pytest.mark.parametrize("action,method,arguments", TRAP_STEPS + [
    ("disconnect_trap", "disconnect", ()),
])
def test_trap_error_propagates_and_blocks_further_commands(doubles, action, method, arguments):
    controller, trap, _ = doubles
    error = OSError("trap adapter failure")
    getattr(trap, method).side_effect = error
    for operation, _, params in TRAP_STEPS:
        if operation == action:
            break
        getattr(controller, operation)(*params)
    previous = len(controller.events)
    with pytest.raises(OSError) as caught:
        getattr(controller, action)(*arguments)
    assert caught.value is error
    assert controller.state is ExperimentState.FAULT
    assert len(controller.events) == previous + 1
    event = controller.events[-1]
    assert event.action == action and event.success is False
    assert event.details["error"] == str(error)
    assert event.timestamp.utcoffset() is not None

    calls = list(trap.method_calls)
    for operation, _, params in TRAP_STEPS:
        with pytest.raises(RuntimeError):
            getattr(controller, operation)(*params)
        assert controller.state is ExperimentState.FAULT
    assert trap.method_calls == calls


def test_disconnect_failure_during_fault_allows_retry_and_recovery(doubles):
    controller, trap, _ = doubles
    controller.connect_trap()
    trap.configure_channels.side_effect = [OSError("setup failed"), None]
    with pytest.raises(OSError, match="setup failed"):
        controller.configure_channels()
    trap.disconnect.side_effect = [OSError("disconnect failed"), None]
    with pytest.raises(OSError, match="disconnect failed"):
        controller.disconnect_trap()
    assert controller.state is ExperimentState.FAULT
    assert controller.events[-1].details == {"error": "disconnect failed"}
    controller.disconnect_trap()
    assert controller.state is ExperimentState.DISCONNECTED
    assert [(event.action, event.success) for event in controller.events[-2:]] == [
        ("disconnect_trap", False), ("disconnect_trap", True),
    ]
    setup_idle(controller)
    assert controller.state is ExperimentState.IDLE_READY


@pytest.mark.parametrize("action,method,connected", [
    ("connect_camera", "connect", False),
    ("capture_image", "capture_image", True),
    ("disconnect_camera", "disconnect", True),
])
def test_camera_failure_is_logged_without_advancing_either_state(doubles, action, method, connected):
    controller, _, camera = doubles
    setup_idle(controller)
    if connected:
        controller.connect_camera()
    error = OSError("camera adapter failure")
    getattr(camera, method).side_effect = error
    with pytest.raises(OSError) as caught:
        getattr(controller, action)()
    assert caught.value is error
    assert controller.camera_connected is connected
    assert controller.state is ExperimentState.IDLE_READY
    event = controller.events[-1]
    assert event.action == action and event.success is False
    assert event.details == {"error": str(error)}
    assert event.timestamp.utcoffset() is not None


def test_event_snapshots_protect_history(simulation):
    controller, _, _ = simulation
    setup_idle(controller)
    controller.prepare_ablation(CONFIG)
    history = controller.events
    history[-1].details.clear()
    assert controller.events[-1].details == {"pulse_count": 25}
    controller.execute_ablation(APPROVAL)
    assert len(controller.events) == len(history) + 1


def test_failed_preparation_history_isolated_from_nested_edits(simulation):
    controller, _, _ = simulation
    setup_idle(controller)
    with pytest.raises(TypeError):
        controller.prepare_ablation(SimpleNamespace(pulse_count=[25]))
    before = deepcopy(controller.events)
    controller.events[-1].details["pulse_count"].append(50)
    assert controller.events == before
