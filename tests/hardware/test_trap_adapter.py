"""Contract checks for the abstract trap interface, without hardware drivers."""

import ast
import inspect

import pytest

from src.hardware import trap_adapter
from src.hardware.trap_adapter import TrapAdapter


OPERATIONS = {
    "connect": (),
    "configure_channels": (),
    "apply_idle_settings": (),
    "prepare_ablation": ("config",),
    "execute_ablation": ("approval",),
    "disconnect": (),
}


class RecordingAdapter(TrapAdapter):
    def __init__(self):
        self.calls = []

    def connect(self):
        self.calls.append(("connect",))

    def configure_channels(self):
        self.calls.append(("configure_channels",))

    def apply_idle_settings(self):
        self.calls.append(("apply_idle_settings",))

    def prepare_ablation(self, config):
        self.calls.append(("prepare_ablation", config))

    def execute_ablation(self, approval):
        self.calls.append(("execute_ablation", approval))

    def disconnect(self):
        self.calls.append(("disconnect",))


def test_interface_is_abstract_with_exactly_six_required_operations():
    assert TrapAdapter.__abstractmethods__ == set(OPERATIONS)
    with pytest.raises(TypeError):
        TrapAdapter()


@pytest.mark.parametrize("missing", OPERATIONS)
def test_missing_any_operation_keeps_subclass_abstract(missing):
    methods = {name: getattr(RecordingAdapter, name) for name in OPERATIONS if name != missing}
    incomplete = type("IncompleteAdapter", (TrapAdapter,), methods)
    assert incomplete.__abstractmethods__ == {missing}
    with pytest.raises(TypeError):
        incomplete()


@pytest.mark.parametrize("name,arguments", OPERATIONS.items())
def test_operation_signature(name, arguments):
    signature = inspect.signature(getattr(TrapAdapter, name))
    assert tuple(signature.parameters) == ("self", *arguments)
    signature.bind(object(), **{argument: object() for argument in arguments})
    if arguments:
        signature.bind(object(), object())
        with pytest.raises(TypeError):
            signature.bind(object())


def test_complete_adapter_records_calls_and_dummy_arguments():
    adapter = RecordingAdapter()
    config, approval = object(), object()
    adapter.connect()
    adapter.configure_channels()
    adapter.apply_idle_settings()
    adapter.prepare_ablation(config=config)
    adapter.execute_ablation(approval=approval)
    adapter.disconnect()
    assert adapter.calls == [
        ("connect",), ("configure_channels",), ("apply_idle_settings",),
        ("prepare_ablation", config), ("execute_ablation", approval), ("disconnect",),
    ]


def test_interface_has_no_driver_imports_or_hardware_calls():
    tree = ast.parse(inspect.getsource(trap_adapter))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module == "abc"
        elif isinstance(node, ast.Import):
            assert all(alias.name == "abc" for alias in node.names)
        assert not isinstance(node, ast.Call), ast.unparse(node)
