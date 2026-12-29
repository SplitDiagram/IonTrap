"""Registry behaviour against isolated SQLite files."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from src.database.experiment_database import ExperimentDatabase
from src.database.parameter_definition import ParameterDefinition, ParameterRole
from src.database.parameter_registry import ParameterRegistry


SAMPLE = ParameterDefinition("sample", "Sample", "FLOAT", "MEASUREMENT", "u", "Synthetic reading")
OTHER = ParameterDefinition("another", "Example", "TEXT", "CONFIGURATION")


@pytest.fixture
def database(tmp_path):
    with ExperimentDatabase(tmp_path / "registry.db") as database:
        yield database


@pytest.fixture
def registry(database):
    return ParameterRegistry(database)


@pytest.mark.parametrize("invalid", [None, object(), ":memory:"])
def test_database_dependency(invalid):
    with pytest.raises(TypeError):
        ParameterRegistry(invalid)


def test_register_and_reconstruct(database, registry):
    assert registry.list_parameters() == []
    assert not registry.contains("sample")
    assert registry.register(SAMPLE) is True
    assert registry.contains("sample")
    assert registry.register(replace(SAMPLE)) is False
    assert registry.get("sample") == SAMPLE
    with database.transaction() as connection:
        rows = connection.execute("SELECT * FROM parameter_definitions").fetchall()
        assert [dict(row) for row in rows] == [{
            "parameter_id": "sample", "display_name": "Sample", "data_type": "FLOAT",
            "role": "MEASUREMENT", "unit": "u", "description": "Synthetic reading",
        }]


@pytest.mark.parametrize("changes", [
    {"unit": None}, {"data_type": "INTEGER"}, {"role": "CONTROL"},
    {"display_name": "Changed"}, {"description": "Changed"},
])
def test_conflicts_never_reinterpret_existing_definition(registry, changes):
    registry.register(SAMPLE)
    with pytest.raises(ValueError, match="Conflicting"):
        registry.register(replace(SAMPLE, **changes))
    assert registry.get("sample") == SAMPLE


def test_iterables_duplicates_counts_and_order(registry):
    assert registry.register_many([]) == 0
    assert registry.register_many((SAMPLE,)) == 1
    batch = (item for item in [replace(SAMPLE), OTHER, replace(OTHER)])
    assert registry.register_many(batch) == 1
    assert registry.list_parameters() == [OTHER, SAMPLE]


def test_invalid_batch_rejected_before_transaction(database, registry):
    with patch.object(database, "transaction", wraps=database.transaction) as transaction:
        with pytest.raises(TypeError):
            registry.register_many([SAMPLE, None])
        with pytest.raises(TypeError):
            registry.register({"parameter_id": "test"})
        transaction.assert_not_called()
    assert registry.list_parameters() == []


def test_late_conflict_rolls_back_batch_and_allows_retry(registry):
    registry.register(SAMPLE)
    with pytest.raises(ValueError, match="Conflicting"):
        registry.register_many([OTHER, replace(SAMPLE, unit="different")])
    assert registry.list_parameters() == [SAMPLE]
    assert registry.register(OTHER)


@pytest.mark.parametrize("role", list(ParameterRole))
def test_role_filters_accept_enum_and_string(registry, role):
    control = replace(SAMPLE, parameter_id="control", role="CONTROL")
    definitions = [OTHER, control, SAMPLE]
    registry.register_many(reversed(definitions))
    expected = [item for item in definitions if item.role is role]
    assert registry.list_parameters(role) == registry.list_parameters(role.value) == expected


@pytest.mark.parametrize("role,error", [("control", ValueError), (1, TypeError)])
def test_invalid_role_filters(registry, role, error):
    with pytest.raises(error):
        registry.list_parameters(role)


@pytest.mark.parametrize("identifier,error", [(None, TypeError), (42, TypeError), ("", ValueError), (" \n", ValueError)])
def test_invalid_lookup_arguments(registry, identifier, error):
    for lookup in (registry.get, registry.contains):
        with pytest.raises(error):
            lookup(identifier)


def test_unknown_identifier_never_supplies_a_default(registry):
    with pytest.raises(KeyError):
        registry.get("unknown")
    for operation in (registry.validate_value, registry.encode_value, registry.decode_value):
        with pytest.raises(KeyError):
            operation("unknown", "0")


@pytest.mark.parametrize("kind,value,expected,encoded", [
    ("FLOAT", 7, 7.0, "7.0"), ("INTEGER", 8, 8, "8"), ("BOOLEAN", False, False, "false"),
    ("TEXT", " Δ ", " Δ ", " Δ "),
])
def test_registered_type_drives_conversion(registry, kind, value, expected, encoded):
    registry.register(replace(SAMPLE, data_type=kind))
    assert registry.encode_value("sample", value) == encoded
    for result in (registry.validate_value("sample", value), registry.decode_value("sample", encoded)):
        assert result == expected and type(result) is type(expected)
    with pytest.raises(TypeError):
        registry.validate_value("sample", None)


def test_reopening_same_database_restores_registry(database, registry):
    registry.register(SAMPLE)
    database.close()
    with pytest.raises(RuntimeError, match="open"):
        ParameterRegistry(database)
    for operation, args in [(registry.get, ("sample",)), (registry.contains, ("sample",)),
                            (registry.register, (OTHER,)), (registry.list_parameters, ()),
                            (registry.register_many, ([OTHER],)), (registry.encode_value, ("sample", 1))]:
        with pytest.raises(RuntimeError, match="closed"):
            operation(*args)
    database.open()
    assert registry.list_parameters() == [SAMPLE]
    assert registry.register(OTHER)
    assert registry.get("sample") == SAMPLE


def test_preload_definition_before_logger_transaction(database, registry):
    registry.register(SAMPLE)
    definition = registry.get("sample")
    with database.transaction() as connection:
        with pytest.raises(RuntimeError, match="Nested"):
            registry.encode_value("sample", 2)
        assert connection.in_transaction
        assert connection.execute("SELECT ?", (definition.encode_value(2),)).fetchone()[0] == "2.0"
    assert registry.get("sample") == SAMPLE


def test_sql_like_text_stays_data(database, registry):
    text = "O'Brien'); DROP TABLE parameter_definitions; --"
    item = replace(OTHER, display_name=text, description=text)
    registry.register(item)
    encoded = registry.encode_value("another", text)
    with database.transaction() as connection:
        stored = connection.execute("SELECT ?", (encoded,)).fetchone()[0]
    assert registry.decode_value("another", stored) == text
    assert registry.list_parameters() == [item]
    assert not registry.contains("' OR 1=1 --")


@pytest.mark.parametrize("field,value", [("unit", "  "), ("description", ""), ("display_name", "\t")])
def test_corrupt_metadata_rejected_on_read(database, registry, field, value):
    registry.register(SAMPLE)
    with database.transaction() as connection:
        connection.execute(f"UPDATE parameter_definitions SET {field}=?", (value,))
    with pytest.raises(ValueError):
        registry.get("sample")
    with pytest.raises(ValueError):
        registry.list_parameters()
