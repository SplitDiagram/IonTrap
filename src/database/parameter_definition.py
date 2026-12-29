
import math
import re

from dataclasses import dataclass
from enum import Enum
from decimal import Decimal


class ParameterDataType(str, Enum):
    """Supported experimental parameter data types."""

    INTEGER = "INTEGER"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    TEXT = "TEXT"


class ParameterRole(str, Enum):
    """The purpose of a parameter within an experiment."""

    CONFIGURATION = "CONFIGURATION"
    CONTROL = "CONTROL"
    MEASUREMENT = "MEASUREMENT"


ParameterValue = int | float | bool | str


@dataclass(frozen=True)
class ParameterDefinition:
    """
    Describes a single experimental parameter.

    Responsible for:
        - Parameter metadata.
        - Data-type validation.
        - Conversion between Python values and SQLite text.

    Does not define physical equipment operating limits.

    e.g. 
    current = ParameterDefinition(
    parameter_id="ablation_current",
    display_name="Ablation Current",
    data_type=ParameterDataType.FLOAT,
    role=ParameterRole.MEASUREMENT,
    unit="nA",
    description="Manually observed ablation current",
)
    """

    parameter_id: str
    display_name: str
    data_type: ParameterDataType
    role: ParameterRole

    unit: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        """Validate the parameter definition."""

        # Validate the machine-readable identifier.
        if not isinstance(self.parameter_id, str):
            raise TypeError("parameter_id must be a string")

        if re.fullmatch(
            r"[a-z][a-z0-9_]*",
            self.parameter_id,
        ) is None:
            raise ValueError(
                "parameter_id must use lowercase letters, "
                "numbers and underscores, starting with a letter"
            )

        # Validate the human-readable name.
        if not isinstance(self.display_name, str):
            raise TypeError("display_name must be a string")

        if not self.display_name.strip():
            raise ValueError("display_name cannot be empty")

        # Accept valid enum instances or their string values.
        if not isinstance(self.data_type, str):
            raise TypeError(
                "data_type must be a ParameterDataType or string"
            )

        if not isinstance(self.role, str):
            raise TypeError(
                "role must be a ParameterRole or string"
            )

        object.__setattr__(
            self,
            "data_type",
            ParameterDataType(self.data_type),
        )

        object.__setattr__(
            self,
            "role",
            ParameterRole(self.role),
        )

        # Optional metadata must be meaningful text.
        self._validate_optional_text("unit", self.unit)

        self._validate_optional_text(
            "description",
            self.description,
        )

    @staticmethod
    def _validate_optional_text(
        name: str,
        value: str | None,
    ) -> None:

        if value is None:
            return

        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string or None")

        if not value.strip():
            raise ValueError(f"{name} cannot be empty")

    # --------------------------------------------------
    # Value validation
    # --------------------------------------------------

    def validate_value(
        self,
        value: ParameterValue,
    ) -> ParameterValue:
        """
        Validate and return a correctly typed Python value.

        Numeric strings are deliberately not accepted here.
        Use decode_value() for stored textual values.
        """

        if self.data_type == ParameterDataType.INTEGER:

            # bool is a subclass of int in Python,
            # so use an exact type check.
            if type(value) is not int:
                raise TypeError(
                    f"{self.parameter_id} requires an integer"
                )

            return value

        if self.data_type == ParameterDataType.FLOAT:

            if type(value) not in (int, float):
                raise TypeError(
                    f"{self.parameter_id} requires a numeric value"
                )

            try:
                result = float(value)
            except OverflowError as error:
                raise ValueError(
                    f"{self.parameter_id} exceeds float range"
                ) from error

            if not math.isfinite(result):
                raise ValueError(
                    f"{self.parameter_id} must be finite"
                )

            return result

        if self.data_type == ParameterDataType.BOOLEAN:

            if type(value) is not bool:
                raise TypeError(
                    f"{self.parameter_id} requires a boolean"
                )

            return value

        if self.data_type == ParameterDataType.TEXT:

            if not isinstance(value, str):
                raise TypeError(
                    f"{self.parameter_id} requires text"
                )

            return value

        raise RuntimeError(
            f"Unsupported data type: {self.data_type}"
        )

    # --------------------------------------------------
    # Database encoding
    # --------------------------------------------------

    def encode_value(
        self,
        value: ParameterValue,
    ) -> str:
        """
        Convert a validated Python value into SQLite text.

        Examples:
            30      -> "30"
            48.5    -> "48.5"
            True    -> "true"
        """

        validated = self.validate_value(value)

        if self.data_type == ParameterDataType.BOOLEAN:
            return "true" if validated else "false"

        return str(validated)

    # --------------------------------------------------
    # Database decoding
    # --------------------------------------------------

    def decode_value(
        self,
        stored_value: str,
    ) -> ParameterValue:
        """
        Convert a stored textual value back into Python.

        Invalid or corrupted stored values are rejected.
        """

        if not isinstance(stored_value, str):
            raise TypeError(
                "Stored parameter value must be text"
            )

        if self.data_type == ParameterDataType.INTEGER:

            if re.fullmatch(
                r"[+-]?[0-9]+",
                stored_value,
            ) is None:
                raise ValueError(
                    f"Invalid stored integer: {stored_value!r}"
                )

            return self.validate_value(
                int(stored_value)
            )

        if self.data_type == ParameterDataType.FLOAT:

            # Accept ordinary decimal and scientific notation.
            # Reject whitespace, NaN, infinity and malformed text.
            pattern = (
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?"
                r"|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
            )

            if re.fullmatch(pattern, stored_value) is None:
                raise ValueError(
                    f"Invalid stored float: {stored_value!r}"
                )

            decoded = float(stored_value)

            # Prevent nonzero measurements from silently
            # underflowing to zero during conversion.
            if decoded == 0.0 and not Decimal(stored_value).is_zero():
                raise ValueError(
                    f"{self.parameter_id} is too small "
                    "to represent as a nonzero float"
                )

            return self.validate_value(decoded)

        if self.data_type == ParameterDataType.BOOLEAN:

            if stored_value == "true":
                return True

            if stored_value == "false":
                return False

            raise ValueError(
                f"Invalid stored boolean: {stored_value!r}"
            )

        if self.data_type == ParameterDataType.TEXT:
            return stored_value

        raise RuntimeError(
            f"Unsupported data type: {self.data_type}"
        )
