
import sqlite3

from collections.abc import Iterable

from .experiment_database import ExperimentDatabase

from .parameter_definition import (
    ParameterDefinition,
    ParameterDataType,
    ParameterRole,
    ParameterValue,
)


class ParameterRegistry:
    """
    Manages experimental parameter definitions.

    Responsibilities:
        - Register new parameter definitions.
        - Retrieve definitions from SQLite.
        - Validate and convert parameter values.
        - Prevent conflicting parameter definitions.

    Does not record experiment events or control hardware.
    """

    def __init__(
        self,
        database: ExperimentDatabase,
    ) -> None:

        if not isinstance(database, ExperimentDatabase):
            raise TypeError(
                "database must be an ExperimentDatabase"
            )

        if not database.is_open:
            raise RuntimeError(
                "Experiment database must be open"
            )

        self._database = database

    # --------------------------------------------------
    # Registration
    # --------------------------------------------------

    def register(
        self,
        definition: ParameterDefinition,
    ) -> bool:
        """
        Register one parameter definition.

        Returns:
            True if a new definition was inserted.
            False if an identical definition already exists.

        Conflicting definitions raise ValueError.
        """

        self._validate_definition(definition)

        with self._database.transaction() as connection:

            return self._register_definition(
                connection,
                definition,
            )

    def register_many(
        self,
        definitions: Iterable[ParameterDefinition],
    ) -> int:
        """
        Register multiple definitions atomically.

        Returns the number of newly inserted definitions.

        If any definition conflicts with an existing one,
        the entire registration operation is rolled back.
        """

        definitions = tuple(definitions)

        for definition in definitions:
            self._validate_definition(definition)

        inserted_count = 0

        with self._database.transaction() as connection:

            for definition in definitions:

                inserted = self._register_definition(
                    connection,
                    definition,
                )

                if inserted:
                    inserted_count += 1

        return inserted_count

    @staticmethod
    def _validate_definition(
        definition: ParameterDefinition,
    ) -> None:

        if not isinstance(definition, ParameterDefinition):
            raise TypeError(
                "definition must be a ParameterDefinition"
            )

    def _register_definition(
        self,
        connection: sqlite3.Connection,
        definition: ParameterDefinition,
    ) -> bool:
        """Register a definition using an existing transaction."""

        row = connection.execute(
            """
            SELECT *
            FROM parameter_definitions
            WHERE parameter_id = ?
            """,
            (definition.parameter_id,),
        ).fetchone()

        if row is not None:

            existing = self._from_row(row)

            # Identical registration is safe to repeat.
            if existing == definition:
                return False

            # Never silently reinterpret historical values.
            raise ValueError(
                f"Conflicting definition for parameter "
                f"'{definition.parameter_id}'"
            )

        connection.execute(
            """
            INSERT INTO parameter_definitions (
                parameter_id,
                display_name,
                unit,
                data_type,
                role,
                description
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                definition.parameter_id,
                definition.display_name,
                definition.unit,
                definition.data_type.value,
                definition.role.value,
                definition.description,
            ),
        )

        return True

    # --------------------------------------------------
    # Retrieval
    # --------------------------------------------------

    def get(
        self,
        parameter_id: str,
    ) -> ParameterDefinition:
        """Retrieve a registered parameter definition."""

        self._validate_parameter_id(parameter_id)

        with self._database.transaction() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM parameter_definitions
                WHERE parameter_id = ?
                """,
                (parameter_id,),
            ).fetchone()

        if row is None:
            raise KeyError(
                f"Unknown parameter: {parameter_id}"
            )

        return self._from_row(row)

    def contains(
        self,
        parameter_id: str,
    ) -> bool:
        """Return whether a parameter is registered."""

        self._validate_parameter_id(parameter_id)

        with self._database.transaction() as connection:

            row = connection.execute(
                """
                SELECT 1
                FROM parameter_definitions
                WHERE parameter_id = ?
                """,
                (parameter_id,),
            ).fetchone()

        return row is not None

    def list_parameters(
        self,
        role: ParameterRole | None = None,
    ) -> list[ParameterDefinition]:
        """
        Return registered definitions in identifier order.

        Optionally restrict results to one parameter role.
        """

        with self._database.transaction() as connection:

            if role is None:

                rows = connection.execute(
                    """
                    SELECT *
                    FROM parameter_definitions
                    ORDER BY parameter_id
                    """
                ).fetchall()

            else:

                if not isinstance(role, str):
                    raise TypeError(
                        "role must be a ParameterRole or string"
                    )

                role = ParameterRole(role)

                rows = connection.execute(
                    """
                    SELECT *
                    FROM parameter_definitions
                    WHERE role = ?
                    ORDER BY parameter_id
                    """,
                    (role.value,),
                ).fetchall()

        return [
            self._from_row(row)
            for row in rows
        ]

    # --------------------------------------------------
    # Value validation and conversion
    # --------------------------------------------------

    def validate_value(
        self,
        parameter_id: str,
        value: ParameterValue,
    ) -> ParameterValue:
        """Validate a value using its registered definition."""

        definition = self.get(parameter_id)

        return definition.validate_value(value)

    def encode_value(
        self,
        parameter_id: str,
        value: ParameterValue,
    ) -> str:
        """Convert a parameter value into SQLite text."""

        definition = self.get(parameter_id)

        return definition.encode_value(value)

    def decode_value(
        self,
        parameter_id: str,
        stored_value: str,
    ) -> ParameterValue:
        """Convert stored text into a typed Python value."""

        definition = self.get(parameter_id)

        return definition.decode_value(stored_value)

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    @staticmethod
    def _validate_parameter_id(
        parameter_id: str,
    ) -> None:

        if not isinstance(parameter_id, str):
            raise TypeError(
                "parameter_id must be a string"
            )

        if not parameter_id.strip():
            raise ValueError(
                "parameter_id cannot be empty"
            )

    @staticmethod
    def _from_row(
        row: sqlite3.Row,
    ) -> ParameterDefinition:
        """Reconstruct a definition from a database row."""

        return ParameterDefinition(
            parameter_id=row["parameter_id"],
            display_name=row["display_name"],
            unit=row["unit"],
            data_type=ParameterDataType(
                row["data_type"]
            ),
            role=ParameterRole(
                row["role"]
            ),
            description=row["description"],
        )
