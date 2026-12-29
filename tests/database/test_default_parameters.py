"""Default definitions describe metadata only."""

import ast
import inspect

from src.database import default_parameters
from src.database.default_parameters import DEFAULT_PARAMETERS
from src.database.experiment_database import ExperimentDatabase
from src.database.parameter_definition import ParameterDefinition
from src.database.parameter_registry import ParameterRegistry


def test_exact_initial_catalogue_and_units():
    actual = {item.parameter_id: (item.data_type.value, item.role.value, item.unit)
              for item in DEFAULT_PARAMETERS}
    assert len(DEFAULT_PARAMETERS) == len(actual) == 8
    assert actual == {
        "ablation_pulses": ("INTEGER", "CONFIGURATION", "pulses"),
        "ablation_current": ("FLOAT", "MEASUREMENT", "nA"),
        "waveplate_angle": ("FLOAT", "CONTROL", None),
        "trap_drive_amp": ("FLOAT", "CONTROL", None),
        "fdt_amplitude": ("FLOAT", "CONTROL", None),
        "ndt_amplitude": ("FLOAT", "CONTROL", None),
        "endcap_1": ("FLOAT", "CONTROL", "V"),
        "endcap_2": ("FLOAT", "CONTROL", "V"),
    }


def test_registration_adds_only_definitions_and_allows_extension(tmp_path):
    with ExperimentDatabase(tmp_path / "defaults.db") as database:
        registry = ParameterRegistry(database)
        assert registry.register_many(DEFAULT_PARAMETERS) == 8
        assert registry.register_many(DEFAULT_PARAMETERS) == 0
        extra = ParameterDefinition("synthetic", "Synthetic", "BOOLEAN", "MEASUREMENT")
        assert registry.register(extra)
        assert set(registry.list_parameters()) == {*DEFAULT_PARAMETERS, extra}
        with database.transaction() as connection:
            assert connection.execute("SELECT count(*) FROM parameter_values").fetchone()[0] == 0
            assert connection.execute("SELECT count(*) FROM events").fetchone()[0] == 0


def test_catalogue_only_imports_and_constructs_definition_types():
    for node in ast.walk(ast.parse(inspect.getsource(default_parameters))):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert isinstance(node, ast.ImportFrom) and node.module == "parameter_definition"
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name) and node.func.id == "ParameterDefinition"
