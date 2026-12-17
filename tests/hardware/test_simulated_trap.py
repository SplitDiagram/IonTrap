"""Hardware-free contract tests for the simulated setup and approval workflow."""

import ast
import inspect
from unittest.mock import patch

import pytest

from src.hardware import simulated_trap
from src.hardware.simulated_trap import (
    AblationConfig, SimulatedTrapAdapter, SimulationApproval, TrapState,
)
from src.hardware.trap_adapter import TrapAdapter


CHANNELS = (
    "DDS1Freq", "DDS1Amp", "DDS2Freq", "DDS2Amp",
    "DDS3Freq", "DDS3Amp", "DDS4Freq", "DDS4Amp",
    "DAC1A", "DAC1B", "DAC1C", "DAC1D", "DIO1", "DIO2",
    "Counter1Gate", "Counter2Gate", "Counter3Gate", "TriggeredSampler",
)
APPROVAL = SimulationApproval(operator="test-operator", approved=True)


def setup_idle(trap):
    trap.connect()
    trap.configure_channels()
    trap.apply_idle_settings()


@pytest.fixture
def idle():
    trap = SimulatedTrapAdapter()
    setup_idle(trap)
    return trap


def snapshot(trap):
    return trap.state, trap.channels, trap.prepared_ablation, trap.events


def test_concrete_adapter_starts_disconnected():
    trap = SimulatedTrapAdapter()
    assert isinstance(trap, TrapAdapter)
    assert all(callable(getattr(trap, name)) for name in TrapAdapter.__abstractmethods__)
    assert snapshot(trap) == (TrapState.DISCONNECTED, (), None, [])


def test_setup_transitions_and_channel_order():
    trap = SimulatedTrapAdapter()
    trap.connect()
    assert trap.state is TrapState.CONNECTED
    assert trap.channels == ()
    trap.configure_channels()
    assert trap.state is TrapState.CHANNELS_CONFIGURED
    assert trap.channels == CHANNELS
    trap.apply_idle_settings()
    assert trap.state is TrapState.IDLE_READY
    assert trap.prepared_ablation is None


@pytest.mark.parametrize("count", [5, 35, 70])
def test_approved_sequence_is_consumed_once(idle, count):
    idle.prepare_ablation(AblationConfig(pulse_count=count))
    assert idle.state is TrapState.ABLATION_PREPARED
    assert idle.prepared_ablation.pulse_count == count
    idle.execute_ablation(APPROVAL)
    assert idle.state is TrapState.IDLE_READY
    assert idle.prepared_ablation is None
    before = snapshot(idle)
    with pytest.raises(RuntimeError):
        idle.execute_ablation(APPROVAL)
    assert snapshot(idle) == before
    idle.prepare_ablation(AblationConfig())
    idle.execute_ablation(APPROVAL)
    assert idle.events[-1]["pulse_count"] == 30


@pytest.mark.parametrize("count", [-5, 0, 4, 6, 69, 71, 75])
def test_invalid_pulse_range_or_increment(count):
    with pytest.raises(ValueError):
        AblationConfig(count)


@pytest.mark.parametrize("count", [True, False, 30.0, "30", None, [30]])
def test_pulse_count_requires_an_integer(count):
    with pytest.raises(TypeError):
        AblationConfig(count)


@pytest.mark.parametrize("config", [None, 30, {"pulse_count": 30}])
def test_preparation_requires_config_object(idle, config):
    before = snapshot(idle)
    with pytest.raises(TypeError):
        idle.prepare_ablation(config)
    assert snapshot(idle) == before


@pytest.mark.parametrize("operator,approved,error", [
    (None, True, TypeError), ("", True, ValueError), ("  ", True, ValueError),
    ("tester", 1, TypeError), ("tester", "yes", TypeError),
])
def test_invalid_approval_records(operator, approved, error):
    with pytest.raises(error):
        SimulationApproval(operator, approved)


@pytest.mark.parametrize("arguments,error", [
    ((), TypeError), ((None,), TypeError), ((True,), TypeError),
    (({"approved": True},), TypeError),
    ((SimulationApproval("tester", False),), PermissionError),
])
def test_missing_invalid_or_rejected_approval_preserves_preparation(idle, arguments, error):
    idle.prepare_ablation(AblationConfig())
    before = snapshot(idle)
    with pytest.raises(error):
        idle.execute_ablation(*arguments)
    assert snapshot(idle) == before


def test_wrong_order_never_changes_state_or_history():
    trap = SimulatedTrapAdapter()
    steps = [
        (trap.connect, ()),
        (trap.configure_channels, ()),
        (trap.apply_idle_settings, ()),
        (trap.prepare_ablation, (AblationConfig(),)),
        (trap.execute_ablation, (APPROVAL,)),
    ]
    for next_operation, arguments in steps:
        before = snapshot(trap)
        for operation, params in steps:
            if operation != next_operation:
                with pytest.raises(RuntimeError):
                    operation(*params)
                assert snapshot(trap) == before
        next_operation(*arguments)


def test_disconnect_discards_preparation_and_requires_fresh_setup(idle):
    idle.prepare_ablation(AblationConfig(45))
    idle.disconnect()
    assert idle.state is TrapState.DISCONNECTED
    assert idle.channels == ()
    assert idle.prepared_ablation is None
    before = snapshot(idle)
    for operation, arguments in [
        (idle.configure_channels, ()), (idle.apply_idle_settings, ()),
        (idle.prepare_ablation, (AblationConfig(),)),
        (idle.execute_ablation, (APPROVAL,)), (idle.disconnect, ()),
    ]:
        with pytest.raises(RuntimeError):
            operation(*arguments)
        assert snapshot(idle) == before
    setup_idle(idle)
    with pytest.raises(RuntimeError):
        idle.execute_ablation(APPROVAL)
    assert not any(event["action"] == "execute_ablation" for event in idle.events)


def test_repeated_sessions_append_identical_ordered_events():
    trap = SimulatedTrapAdapter()
    expected = [
        {"action": "connect"},
        {"action": "configure_channels", "channel_count": 18},
        {"action": "apply_idle_settings"},
        {"action": "prepare_ablation", "pulse_count": 25},
        {"action": "execute_ablation", "pulse_count": 25,
         "operator": "test-operator", "simulated": True},
        {"action": "disconnect"},
    ]
    for session in (1, 2):
        setup_idle(trap)
        trap.prepare_ablation(AblationConfig(25))
        trap.execute_ablation(APPROVAL)
        trap.disconnect()
        assert trap.events == expected * session
        assert trap.state is TrapState.DISCONNECTED


def test_returned_history_cannot_edit_internal_events(idle):
    history = idle.events
    history[1]["channel_count"] = -1
    history.clear()
    assert len(idle.events) == 3
    assert idle.events[1] == {"action": "configure_channels", "channel_count": 18}


def test_simulation_uses_no_drivers_device_access_or_delays():
    tree = ast.parse(inspect.getsource(simulated_trap))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"dataclasses", "enum", "trap_adapter"}
        elif isinstance(node, ast.Import):
            assert all(alias.name in {"dataclasses", "enum"} for alias in node.names)

    with (
        patch("builtins.open", side_effect=AssertionError("device access")),
        patch("os.open", side_effect=AssertionError("device access")),
        patch("socket.socket", side_effect=AssertionError("socket access")),
        patch("time.sleep", side_effect=AssertionError("delay")),
    ):
        trap = SimulatedTrapAdapter()
        setup_idle(trap)
        trap.prepare_ablation(AblationConfig())
        trap.execute_ablation(APPROVAL)
        trap.disconnect()
