
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .database_schema import (
    SCHEMA_VERSION,
    REQUIRED_TABLES,
    SCHEMA_STATEMENTS,
)


class ExperimentDatabase:
    """
    Manages the SQLite experiment database.

    Responsibilities:
        - Open and close database connections.
        - Initialise the database schema.
        - Enforce foreign-key constraints.
        - Check schema compatibility.
        - Manage database transactions.

    Does not contain experimental or hardware logic.
    """

    def __init__(
        self,
        database_path: str | Path,
    ) -> None:

        if not isinstance(database_path, (str, Path)):
            raise TypeError(
                "database_path must be a string or Path"
            )

        if not str(database_path).strip():
            raise ValueError(
                "database_path cannot be empty"
            )

        self._path = str(database_path)

        self._connection: sqlite3.Connection | None = None

        self.open()

    # --------------------------------------------------
    # Properties
    # --------------------------------------------------

    @property
    def path(self) -> str:
        """Database file path."""
        return self._path

    @property
    def is_open(self) -> bool:
        """Whether the database connection is open."""
        return self._connection is not None

    @property
    def schema_version(self) -> int:
        """Return the schema version stored in SQLite."""

        connection = self._require_connection()

        row = connection.execute(
            "PRAGMA user_version"
        ).fetchone()

        return int(row[0])

    # --------------------------------------------------
    # Connection management
    # --------------------------------------------------

    def open(self) -> None:
        """
        Open the database and initialise its schema.

        Existing compatible databases are preserved.
        """

        if self.is_open:
            return

        # In-memory databases do not need directories.
        if self._path != ":memory:":
            path = Path(self._path)

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        connection = sqlite3.connect(
            self._path,
            timeout=5.0,
            isolation_level=None,
        )

        self._connection = connection

        try:
            # Rows can be accessed by column name.
            connection.row_factory = sqlite3.Row

            # SQLite requires this for every connection.
            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            enabled = connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()

            if enabled is None or enabled[0] != 1:
                raise RuntimeError(
                    "Could not enable foreign-key enforcement"
                )

            self._initialise_schema()

        except BaseException:
            connection.close()
            self._connection = None
            raise

    def close(self) -> None:
        """Close the database connection."""

        if self._connection is None:
            return

        if self._connection.in_transaction:
            raise RuntimeError(
                "Cannot close during an active transaction"
            )

        self._connection.close()
        self._connection = None

    def _require_connection(self) -> sqlite3.Connection:
        """Return the connection or raise if closed."""

        if self._connection is None:
            raise RuntimeError(
                "Experiment database is closed"
            )

        return self._connection

    # --------------------------------------------------
    # Schema management
    # --------------------------------------------------

    def _initialise_schema(self) -> None:
        """
        Create a new schema or validate an existing one.

        Schema creation is performed in one transaction,
        so a failure cannot leave a partially created schema.
        """

        with self.transaction() as connection:

            version = self.schema_version

            if version == 0:
                # Refuse to initialise an existing,
                # unrecognised database.
                existing_objects = connection.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE name NOT GLOB 'sqlite_*'
                    """
                ).fetchall()

                if existing_objects:
                    raise RuntimeError(
                        "Database contains an unversioned schema. "
                        "Automatic initialisation was refused."
                    )

                for statement in SCHEMA_STATEMENTS:
                    connection.execute(statement)

                # PRAGMA user_version requires an SQL literal.
                # SCHEMA_VERSION is an internal integer constant.
                connection.execute(
                    f"PRAGMA user_version = {SCHEMA_VERSION}"
                )

            elif version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported database schema version: "
                    f"{version}. "
                    f"Expected {SCHEMA_VERSION}."
                )

            # Validate that the expected tables exist.
            self._validate_schema()

    def _validate_schema(self) -> None:
        """
        Perform a basic compatibility check.

        Checks the presence of all required tables.
        This is not a complete database integrity audit.
        """

        connection = self._require_connection()

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

        existing_tables = {
            row["name"] for row in rows
        }

        missing_tables = (
            set(REQUIRED_TABLES) - existing_tables
        )

        if missing_tables:
            raise RuntimeError(
                "Database is missing required tables: "
                + ", ".join(sorted(missing_tables))
            )

    # --------------------------------------------------
    # Transactions
    # --------------------------------------------------

    @contextmanager
    def transaction(
        self,
    ) -> Iterator[sqlite3.Connection]:
        """
        Execute a group of database operations atomically.

        Successful block:
            COMMIT

        Failed block:
            ROLLBACK and re-raise the original exception.

        Nested transactions are not supported in V1.

        Callers must not commit, roll back or close the
        connection directly inside this context.
        """

        connection = self._require_connection()

        if connection.in_transaction:
            raise RuntimeError(
                "Nested transactions are not supported"
            )

        connection.execute("BEGIN IMMEDIATE")

        try:
            yield connection

            connection.commit()

        except BaseException:
            if connection.in_transaction:
                connection.rollback()

            raise

    # --------------------------------------------------
    # Context manager support
    # --------------------------------------------------

    def __enter__(self) -> "ExperimentDatabase":
        """Allow use with a Python with-statement."""

        self.open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        """Automatically close the database connection."""

        self.close()
