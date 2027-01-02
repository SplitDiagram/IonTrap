"""Stage 6 simulation-only contracts with persisted requests and results."""

import ast
from datetime import datetime, timezone
import inspect
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.automation import experiment_controller
from src.automation.experiment_controller import ExperimentController
from src.automation.experiment_state import ExperimentState
from src.database.experiment_records import AttemptOutcome, ParameterSource, SessionMode
from src.database.parameter_definition import ParameterRole
from src.hardware.camera_adapter import CameraAdapter
from src.hardware.simulated_trap import AblationConfig, SimulationApproval
from src.hardware.trap_adapter import TrapAdapter
from src.hardware.trap_controller import TrapController


CONFIG = AblationConfig(pulse_count=25)
APPROVAL = SimulationApproval(operator="tester", approved=True)


def test_controller_has_no_driver_imports():
    imports = set()
    for node in ast.walk(ast.parse(inspect.getsource(experiment_controller))):
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module)
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
    assert not any("sls" in name.lower() or "serial" in name.lower() or "zwo" in name.lower()
                   for name in imports)


def test_initial_state_and_missing_context(simulation):
    controller = simulation.controller
    assert controller.state is ExperimentState.DISCONNECTED
    assert controller.session_id is controller.attempt_id is None
    assert controller.latest_observation_id is controller.pending_action_id is None
    assert not controller.camera_connected and not controller.trap_connected
    assert simulation.trap.events == []
    for operation in (controller.start_attempt, controller.end_session, controller.capture_image,
                      controller.capture_observation, controller.get_timeline, controller.get_observations,
                      controller.get_latest_measurements, controller.get_latest_parameters,
                      lambda: controller.set_trap_drive(1), lambda: controller.record_ablation_current(1)):
        with pytest.raises(RuntimeError):
            operation()
    assert simulation.reader.list_sessions() == []


@pytest.mark.parametrize("name,interface", [
    ("trap", TrapAdapter), ("trap_controller", TrapController), ("camera", CameraAdapter),
])
def test_rejects_non_simulated_equipment(simulation, name, interface):
    for invalid in (None, Mock(spec=interface)):
        with pytest.raises(TypeError, match="simulated"):
            ExperimentController(**(simulation.components | {name: invalid}))


def test_persistent_lifecycle(active, simulation):
    session, attempt = active.session_id, active.attempt_id
    assert simulation.reader.get_session(session).mode is SessionMode.SIMULATED
    assert simulation.reader.get_attempt(attempt).session_id == session
    for operation in (lambda: active.start_session("duplicate"), active.start_attempt, active.end_session):
        with pytest.raises(RuntimeError):
            operation()
        assert (active.session_id, active.attempt_id) == (session, attempt)
    old = active.capture_observation()
    active.end_attempt(AttemptOutcome.ABORTED)
    assert simulation.reader.get_attempt(attempt).outcome is AttemptOutcome.ABORTED
    assert active.attempt_id is None and active.session_id == session
    second = active.start_attempt()
    assert second != attempt and active.get_observations() == []
    assert active.latest_observation_id is active.pending_action_id is None
    active.end_attempt(AttemptOutcome.INCOMPLETE)
    active.end_session()
    assert active.session_id is None and not simulation.reader.get_session(session).is_active
    assert active.get_observations(attempt)[0].observation_id == old
    assert len(simulation.reader.list_attempts(session)) == 2


def test_lifecycle_write_failures_preserve_identifiers(simulation):
    controller = simulation.controller
    for name, args in [("start_session", ("demo",)), ("start_attempt", ()),
                       ("end_attempt", ("FAILED",)), ("end_session", ())]:
        before = controller.session_id, controller.attempt_id
        with patch.object(simulation.logger, name, side_effect=sqlite3.OperationalError("write")):
            with pytest.raises(sqlite3.OperationalError):
                getattr(controller, name)(*args)
        assert (controller.session_id, controller.attempt_id) == before
        getattr(controller, name)(*args)


@pytest.mark.parametrize("device", ["trap", "camera"])
def test_independent_idempotent_connections(simulation, device):
    controller = simulation.controller
    adapter = getattr(simulation, device)
    for operation in ("connect", "disconnect"):
        method = getattr(controller, f"{operation}_{device}")
        with patch.object(adapter, operation, wraps=getattr(adapter, operation)) as invoked:
            method()
            method()
            invoked.assert_called_once_with()
        assert getattr(controller, f"{device}_connected") is (operation == "connect")
        assert not (controller.trap_connected and controller.camera_connected)
    assert controller.state is ExperimentState.DISCONNECTED


@pytest.mark.parametrize("action,method,connected", [
    ("connect_camera", "connect", False), ("capture_image", "capture_image", True),
    ("disconnect_camera", "disconnect", True),
])
def test_camera_error_preserves_state(ready, simulation, action, method, connected):
    if not connected:
        ready.disconnect_camera()
    prior = ready.get_timeline()
    error = OSError("camera failure")
    with patch.object(simulation.camera, method, side_effect=error), pytest.raises(OSError) as caught:
        getattr(ready, action)()
    assert caught.value is error and ready.camera_connected is connected
    assert ready.state is ExperimentState.IDLE_READY and ready.get_timeline() == prior


def test_trap_connection_failures_and_recovery(simulation):
    controller = simulation.controller
    with patch.object(simulation.trap, "connect", side_effect=OSError), pytest.raises(OSError):
        controller.connect_trap()
    assert not controller.trap_connected and controller.state is ExperimentState.DISCONNECTED
    controller.connect_trap()
    with patch.object(simulation.trap, "disconnect", side_effect=OSError), pytest.raises(OSError):
        controller.disconnect_trap()
    assert controller.trap_connected and controller.state is ExperimentState.FAULT
    controller.disconnect_trap()
    controller.connect_trap()
    assert controller.state is ExperimentState.CONNECTED


STEPS = [
    ("configure_channels", (), "CHANNELS_CONFIGURED", ExperimentState.CHANNELS_CONFIGURED),
    ("apply_idle_settings", (), "IDLE_SETTINGS_APPLIED", ExperimentState.IDLE_READY),
    ("prepare_ablation", (CONFIG,), "ABLATION_PREPARED", ExperimentState.ABLATION_PREPARED),
    ("execute_ablation", (APPROVAL,), "ABLATION_EXECUTED", ExperimentState.IDLE_READY),
]


def test_loading_order_requests_and_approval(active, simulation):
    assert active.state is ExperimentState.CONNECTED
    for index, (method, args, event_type, state) in enumerate(STEPS):
        previous = simulation.trap.events
        for wrong, arguments, _, _ in STEPS[index + 1:]:
            with pytest.raises(RuntimeError):
                getattr(active, wrong)(*arguments)
        assert simulation.trap.events == previous
        original = getattr(simulation.trap, method)

        def invoke(*received):
            event = active.get_timeline()[-1].event
            assert event.event_type == event_type and event.status.value == "REQUESTED"
            if args:
                assert received[0] is args[0]
            return original(*received)

        with patch.object(simulation.trap, method, side_effect=invoke) as mocked:
            action = getattr(active, method)(*args)
            mocked.assert_called_once_with(*args)
        assert active.state is state
        request, result = active.get_timeline()[-2:]
        assert result.event.event_type == "ACTION_RESULT" and result.event.status.value == "COMPLETED"
        assert result.event.parent_event_id == request.event.event_id
        assert result.event.details["simulated"] is True
        if method == "prepare_ablation":
            assert simulation.trap.prepared_ablation is CONFIG
            assert not any(item["action"] == "execute_ablation" for item in simulation.trap.events)
            pulses, = request.parameters
            assert (pulses.parameter_id, pulses.value, pulses.source) == (
                "ablation_pulses", CONFIG.pulse_count, ParameterSource.CONFIGURATION)
            with pytest.raises(RuntimeError):
                active.end_attempt("INCOMPLETE")
        if method == "execute_ablation":
            assert action == active.pending_action_id == request.event.event_id
            assert request.event.details["approved_by"] == APPROVAL.operator
            assert simulation.trap.prepared_ablation is None
    active.dismiss_pending_action("No assessment")
    with pytest.raises(RuntimeError):
        active.execute_ablation(APPROVAL)
    active.prepare_ablation(CONFIG)
    active.execute_ablation(APPROVAL)
    assert len([event for event in simulation.trap.events if event["action"] == "execute_ablation"]) == 2


@pytest.mark.parametrize("approval", [
    None, object(), SimulationApproval("tester", False), SimpleNamespace(approved=1, operator="tester"),
    SimpleNamespace(approved=True), SimpleNamespace(operator="tester"),
    SimpleNamespace(approved=True, operator=123), SimpleNamespace(approved=True, operator="  "),
])
def test_invalid_approval_never_reaches_adapter(ready, simulation, approval):
    ready.prepare_ablation(CONFIG)
    prior = ready.get_timeline()
    with patch.object(simulation.trap, "execute_ablation") as execute:
        with pytest.raises(ValueError):
            ready.execute_ablation(approval)
        execute.assert_not_called()
    assert ready.state is ExperimentState.ABLATION_PREPARED and ready.get_timeline() == prior


def test_missing_approval_and_independent_adapter_guard(ready, simulation):
    with pytest.raises(TypeError):
        ready.prepare_ablation(SimpleNamespace(pulse_count=[25]))
    ready.prepare_ablation(CONFIG)
    with pytest.raises(TypeError):
        ready.execute_ablation()
    with pytest.raises(PermissionError):
        simulation.trap.execute_ablation(SimulationApproval("tester", False))
    with pytest.raises(TypeError, match="SimulationApproval"):
        ready.execute_ablation(SimpleNamespace(approved=True, operator="tester"))
    assert ready.state is ExperimentState.FAULT
    assert ready.get_timeline()[-1].event.status.value == "FAILED"
    ready.disconnect_trap()
    assert simulation.trap.prepared_ablation is None


@pytest.mark.parametrize("index", range(4))
def test_loading_failure_propagates_and_blocks_until_reset(active, simulation, index):
    for method, args, _, _ in STEPS[:index]:
        getattr(active, method)(*args)
    method, args, _, _ = STEPS[index]
    active.capture_observation()
    error = OSError("synthetic failure")
    with patch.object(simulation.trap, method, side_effect=error), pytest.raises(OSError) as caught:
        getattr(active, method)(*args)
    assert caught.value is error and active.state is ExperimentState.FAULT
    assert active.latest_observation_id is None and active.pending_action_id is None
    request, result = active.get_timeline()[-2:]
    assert result.event.parent_event_id == request.event.event_id
    assert result.event.status.value == "FAILED" and result.event.details["error"] == str(error)
    assert result.event.timestamp.utcoffset() is not None
    for step, arguments, _, _ in STEPS:
        with pytest.raises(RuntimeError):
            getattr(active, step)(*arguments)
    active.disconnect_trap()
    active.connect_trap()
    active.configure_channels()
    active.apply_idle_settings()
    assert active.state is ExperimentState.IDLE_READY


@pytest.mark.parametrize("loading", [True, False])
@pytest.mark.parametrize("failure", ["request", "result"])
def test_log_failure_never_replays_operation(ready, simulation, loading, failure):
    before = ready.capture_observation()
    if loading:
        ready.prepare_ablation(CONFIG)
        adapter, method = simulation.trap, "execute_ablation"
        command, argument = ready.execute_ablation, APPROVAL
    else:
        adapter, method = simulation.trap_controller, "set_trap_drive"
        command, argument = ready.set_trap_drive, 1.25
    prior = ready.get_timeline()
    real_log = simulation.logger.record_event

    def fail_selected(**kwargs):
        if (kwargs["event_type"] == "ACTION_RESULT") == (failure == "result"):
            raise sqlite3.OperationalError("log failed")
        return real_log(**kwargs)

    with patch.object(simulation.logger, "record_event", side_effect=fail_selected), \
            patch.object(adapter, method, wraps=getattr(adapter, method)) as invoke:
        with pytest.raises(sqlite3.OperationalError):
            command(argument)
        if failure == "request":
            invoke.assert_not_called()
            assert ready.get_timeline() == prior and ready.latest_observation_id == before
        else:
            assert ready.state is ExperimentState.FAULT and ready.latest_observation_id is None
            assert ready.pending_action_id is None
            assert ready.get_timeline()[-1].event.status.value == "REQUESTED"
            with pytest.raises(RuntimeError):
                command(argument)
            invoke.assert_called_once_with(argument)


@pytest.fixture
def failed_preparation(ready, simulation):
    with simulation.database.transaction() as connection:
        connection.execute("""CREATE TEMP TRIGGER fail_result BEFORE INSERT ON events
                              WHEN NEW.event_type = 'ACTION_RESULT'
                              BEGIN SELECT RAISE(ABORT, 'logging failed'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        ready.prepare_ablation(CONFIG)
    assert ready.state is ExperimentState.FAULT
    assert simulation.trap.prepared_ablation is CONFIG
    with pytest.raises(RuntimeError):
        ready.execute_ablation(APPROVAL)
    assert not any(item["action"] == "execute_ablation" for item in simulation.trap.events)
    failed = ready.attempt_id
    ready.end_attempt("FAILED")
    assert simulation.reader.get_attempt(failed).outcome is AttemptOutcome.FAILED
    assert ready.attempt_id is None and ready.state is ExperimentState.FAULT
    with simulation.database.transaction() as connection:
        connection.execute("DROP TRIGGER fail_result")
    return failed


def test_prepared_sequence_cannot_cross_attempt_after_failed_result(ready, simulation, failed_preparation):
    with pytest.raises(RuntimeError, match="(?i)fault"):
        ready.start_attempt()
    assert ready.attempt_id is None
    assert [item.attempt_id for item in simulation.reader.list_attempts(ready.session_id)] == [failed_preparation]


def test_disconnect_clears_preparation_and_allows_recovery(ready, simulation, failed_preparation):
    ready.disconnect_trap()
    assert simulation.trap.prepared_ablation is None
    assert ready.state is ExperimentState.DISCONNECTED
    ready.connect_trap()
    assert ready.start_attempt() != failed_preparation
    ready.configure_channels()
    ready.apply_idle_settings()
    assert ready.state is ExperimentState.IDLE_READY
    with pytest.raises(RuntimeError):
        ready.execute_ablation(APPROVAL)


def test_manual_parameters_and_measurements(ready, simulation):
    assert ready.get_latest_measurements() == {}
    with patch.object(simulation.trap_controller, "set_trap_drive") as setter:
        ready.record_initial_parameters({"ablation_pulses": 25, "trap_drive_amp": 1.5, "endcap_1": None})
        ready.record_manual_parameter("trap_drive_amp", 2.25, notes="Reported")
        setter.assert_not_called()
    values = ready.get_latest_parameters()
    assert set(values) == {"ablation_pulses", "trap_drive_amp"}
    assert values["ablation_pulses"].source is ParameterSource.CONFIGURATION
    assert values["trap_drive_amp"].source is ParameterSource.MANUAL
    assert values["trap_drive_amp"].value == 2.25
    assert simulation.trap_controller.get_trap_drive() is None
    ready.prepare_ablation(CONFIG)
    request = ready.execute_ablation(APPROVAL)
    observed = datetime(2025, 1, 1, tzinfo=timezone.utc)
    event_id = ready.record_ablation_current(0.0, measured_at=observed)
    measurement = ready.get_latest_measurements()["ablation_current"]
    assert measurement.value == 0.0 and measurement.unit == "nA"
    assert measurement.source is ParameterSource.MANUAL and measurement.role is ParameterRole.MEASUREMENT
    assert measurement.measured_at == observed and measurement.recorded_at != observed
    assert measurement.event_id == event_id and ready.get_timeline()[-1].event.parent_event_id == request
    assert "ablation_current" not in ready.get_latest_parameters()


def test_delayed_current_uses_explicit_loading_action(ready):
    ready.prepare_ablation(CONFIG)
    loading = ready.execute_ablation(APPROVAL)
    observed = ready.get_timeline()[-1].event.timestamp
    ready.dismiss_pending_action("Deferred measurement entry")
    adjustment = ready.set_fdt_amplitude(2.0)
    event_id = ready.record_ablation_current(1.25, measured_at=observed, action_id=loading)
    entry = ready.get_timeline()[-1]
    assert entry.event.event_id == event_id and entry.event.parent_event_id == loading
    assert ready.pending_action_id == adjustment
    measurement, = entry.parameters
    assert measurement.parameter_id == "ablation_current" and measurement.value == 1.25
    assert measurement.source is ParameterSource.MANUAL
    assert measurement.measured_at == observed and measurement.recorded_at == entry.event.timestamp


@pytest.mark.parametrize("case", ["missing", "pending_adjustment", "explicit_adjustment",
                                  "unknown", "other_attempt", "preparation", "result"])
def test_invalid_current_association_leaves_no_records(ready, simulation, case):
    kwargs = {}
    if case in ("pending_adjustment", "explicit_adjustment"):
        adjustment = ready.set_trap_drive(2.0)
        if case == "explicit_adjustment":
            kwargs["action_id"] = adjustment
    elif case == "unknown":
        kwargs["action_id"] = "unknown"
    elif case in ("other_attempt", "preparation", "result"):
        preparation = ready.prepare_ablation(CONFIG)
        execution = ready.execute_ablation(APPROVAL)
        if case == "other_attempt":
            ready.dismiss_pending_action("Close original attempt")
            ready.end_attempt("INCOMPLETE")
            ready.start_attempt()
            kwargs["action_id"] = execution
        elif case == "preparation":
            kwargs["action_id"] = preparation
        else:
            kwargs["action_id"] = ready.get_timeline()[-1].event.event_id
    prior = ready.get_timeline()
    pending = ready.pending_action_id
    history = simulation.reader.get_parameter_history(ready.attempt_id)
    with pytest.raises((KeyError, RuntimeError, ValueError)) as error:
        ready.record_ablation_current(1.25, **kwargs)
    if case == "missing":
        assert "ablation" in str(error.value).lower()
    assert ready.pending_action_id == pending
    assert ready.get_timeline() == prior
    assert simulation.reader.get_parameter_history(ready.attempt_id) == history
    assert ready.get_latest_measurements() == {}


@pytest.mark.parametrize("key,value,error", [
    ("unknown", 1, KeyError), ("ablation_current", 1, ValueError),
    ("ablation_pulses", True, TypeError), ("trap_drive_amp", float("nan"), ValueError),
])
def test_invalid_reported_parameters(active, key, value, error):
    prior = active.get_timeline()
    with pytest.raises(error):
        active.record_initial_parameters({key: value})
    with pytest.raises(error):
        active.record_manual_parameter(key, value)
    assert active.get_timeline() == prior


CONTROLS = [
    ("trap_drive_amp", "trap_drive", ()), ("fdt_amplitude", "fdt_amplitude", ()),
    ("ndt_amplitude", "ndt_amplitude", ()), ("endcap_1", "endcap", (1,)),
    ("endcap_2", "endcap", (2,)),
]


@pytest.mark.parametrize("key,name,args", CONTROLS)
def test_control_delegation_and_provenance(ready, simulation, key, name, args):
    controls = simulation.trap_controller
    setter = getattr(controls, "set_" + name)
    getter = getattr(controls, "get_" + name)
    command = getattr(ready, "set_" + name)
    roi = (1, 1, 8, 8)
    ready.set_analysis_roi(roi)
    order = []

    def set_value(*arguments):
        validate.assert_called_with(key, 2.5)
        request = ready.get_timeline()[-1]
        assert request.event.status.value == "REQUESTED"
        assert request.parameters[0].parameter_id == key
        assert request.parameters[0].source is ParameterSource.REQUESTED
        assert arguments == (*args, 2.5)
        order.append("set")
        setter(*arguments)

    def get_value(*arguments):
        assert arguments == args
        order.append("get")
        return getter(*arguments)

    with patch.object(controls, "set_" + name, side_effect=set_value), \
            patch.object(controls, "get_" + name, side_effect=get_value), \
            patch.object(simulation.registry, "validate_value", wraps=simulation.registry.validate_value) as validate:
        prior = ready.get_timeline()
        with pytest.raises(TypeError):
            command(*args, True)
        validate.assert_called_with(key, True)
        assert not order and ready.get_timeline() == prior
        action = command(*args, 2.5)
    assert order == ["set", "get"]
    assert ready.analysis_roi == (None if name == "endcap" else roi)
    request, result = ready.get_timeline()[-2:]
    assert action == ready.pending_action_id == request.event.event_id
    assert result.event.parent_event_id == action and result.event.event_type == "ACTION_RESULT"
    assert result.event.status.value == "REPORTED_COMPLETED"
    assert result.parameters[0].source is ParameterSource.SIMULATED
    assert ready.get_latest_parameters()[key] == result.parameters[0]
    assert simulation.reader.get_latest_requested_parameters(ready.attempt_id)[key] == request.parameters[0]
    for other, method, electrodes in CONTROLS:
        actual = getattr(controls, "get_" + method)(*electrodes)
        assert actual == (2.5 if other == key else None)


@pytest.mark.parametrize("invalid", [True, 1.0, 0, 3, "2"])
def test_invalid_electrode(ready, simulation, invalid):
    with patch.object(simulation.trap_controller, "set_endcap") as setter:
        with pytest.raises(ValueError):
            ready.set_endcap(invalid, 2.5)
        setter.assert_not_called()


def test_failed_setter_has_no_report(ready, simulation):
    ready.capture_observation()
    controls = simulation.trap_controller
    with patch.object(controls, "get_trap_drive") as getter, \
            patch.object(controls, "set_trap_drive", side_effect=OSError("setter")):
        with pytest.raises(OSError, match="setter"):
            ready.set_trap_drive(1)
        getter.assert_not_called()
    request, result = ready.get_timeline()[-2:]
    assert result.event.status.value == "FAILED" and not result.parameters
    assert result.event.parent_event_id == request.event.event_id
    assert ready.state is ExperimentState.FAULT and ready.latest_observation_id is None


@pytest.mark.parametrize("reported", [None, OSError("readback"), 3.0])
def test_readback_is_independent_of_request(ready, simulation, reported):
    ready.record_manual_parameter("trap_drive_amp", 1)
    with patch.object(simulation.trap_controller, "get_trap_drive", side_effect=[reported]):
        action = ready.set_trap_drive(2)
    request, result = ready.get_timeline()[-2:]
    assert request.parameters[0].value == 2 and ready.pending_action_id == action
    known = ready.get_latest_parameters()["trap_drive_amp"]
    if reported == 3.0:
        assert result.parameters[0].value == known.value == 3.0
    else:
        assert result.event.status.value == "UNVERIFIED" and not result.parameters
        assert known.value == 1
        if isinstance(reported, OSError):
            assert result.event.details["readback_error"] == "readback"
