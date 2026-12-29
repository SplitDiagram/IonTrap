"""Representation tests only; no equipment operating ranges."""

from dataclasses import FrozenInstanceError, replace
import sys

import pytest

from src.database.parameter_definition import ParameterDataType, ParameterDefinition, ParameterRole


def definition(kind):
    return ParameterDefinition("sample_2", "Sample", kind, ParameterRole.CONFIGURATION)


@pytest.mark.parametrize("kind", list(ParameterDataType))
@pytest.mark.parametrize("role", list(ParameterRole))
def test_enum_and_string_construction_are_equivalent(kind, role):
    original = ParameterDefinition("a", "Name", kind, role)
    rebuilt = ParameterDefinition("a", "Name", kind.value, role.value)
    assert original == rebuilt
    assert rebuilt.data_type is kind and rebuilt.role is role
    assert rebuilt.unit is None and rebuilt.description is None


def test_metadata_is_preserved_and_frozen():
    sample = ParameterDefinition("test_2_value", "Test Δ", "FLOAT", "CONTROL", "µ", "Example")
    assert (sample.unit, sample.description) == ("µ", "Example")
    with pytest.raises(FrozenInstanceError):
        sample.unit = "changed"


@pytest.mark.parametrize("identifier", ["", " ", "1a", "_a", "a b", "A", "a-b", "a.", "µ", "a\n"])
def test_invalid_identifier(identifier):
    with pytest.raises(ValueError, match="parameter_id"):
        replace(definition("TEXT"), parameter_id=identifier)


@pytest.mark.parametrize("field", ["parameter_id", "display_name", "unit", "description", "role", "data_type"])
def test_non_string_metadata(field):
    with pytest.raises(TypeError):
        replace(definition("TEXT"), **{field: 1})


@pytest.mark.parametrize("field,value", [
    ("display_name", ""), ("display_name", " \n"), ("unit", " "), ("description", "\t"),
    ("role", "SETUP"), ("data_type", "int"),
])
def test_invalid_metadata(field, value):
    with pytest.raises(ValueError):
        replace(definition("TEXT"), **{field: value})


@pytest.mark.parametrize("kind,values", [
    ("INTEGER", [1.0, 1.5, True, False, "1", object()]),
    ("FLOAT", [True, False, "0.5", object()]),
    ("BOOLEAN", [0, 1, "true", "false", "0", "1"]),
    ("TEXT", [1, False, b"text", 3.5]),
])
def test_no_implicit_coercion_or_missing_values(kind, values):
    parameter = definition(kind)
    for value in [None, *values]:
        with pytest.raises(TypeError):
            parameter.validate_value(value)
        with pytest.raises(TypeError):
            parameter.encode_value(value)
    for stored in (None, 1, False, b"text"):
        with pytest.raises(TypeError):
            parameter.decode_value(stored)


@pytest.mark.parametrize("kind,value,encoded", [
    ("INTEGER", -7, "-7"), ("INTEGER", 0, "0"), ("INTEGER", 42, "42"),
    ("INTEGER", 10**100, "1" + "0"*100),
    ("FLOAT", 3, "3.0"), ("FLOAT", -0.25, "-0.25"), ("FLOAT", 0.0, "0.0"),
    ("FLOAT", -0.0, "-0.0"), ("FLOAT", 1.25e-98, "1.25e-98"),
    ("FLOAT", sys.float_info.max, "1.7976931348623157e+308"), ("FLOAT", 5e-324, "5e-324"),
    ("BOOLEAN", True, "true"), ("BOOLEAN", False, "false"),
    ("TEXT", "", ""), ("TEXT", "plain", "plain"), ("TEXT", " Δ\n測定  ", " Δ\n測定  "),
])
def test_exact_round_trip(kind, value, encoded):
    parameter = definition(kind)
    expected = float(value) if kind == "FLOAT" else value
    assert parameter.encode_value(value) == encoded
    for result in (parameter.validate_value(value), parameter.decode_value(encoded)):
        assert result == expected
        assert type(result) is type(expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10**400])
def test_float_must_be_representable(value):
    with pytest.raises(ValueError):
        definition("FLOAT").validate_value(value)


@pytest.mark.parametrize("text,expected", [("+.5E+2", 50.0), ("-1e-3", -0.001), ("0.", 0.0)])
def test_decimal_and_scientific_notation(text, expected):
    assert definition("FLOAT").decode_value(text) == expected


@pytest.mark.parametrize("kind,malformed", [
    ("INTEGER", ["", "1.0", "1e2", " 1", "1_2", "--2", "+"]),
    ("FLOAT", ["", ".", "1e", " 3", "2_0", "NaN", "inf", "-Infinity", "1e999"]),
    ("BOOLEAN", ["", "True", "FALSE", "1", "0", " true", "yes"]),
])
def test_corrupted_text_rejected(kind, malformed):
    for stored in malformed:
        with pytest.raises(ValueError):
            definition(kind).decode_value(stored)


def test_nonzero_stored_measurement_must_not_underflow_to_zero():
    with pytest.raises(ValueError):
        definition("FLOAT").decode_value("1e-9999")
