
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from src.database.experiment_database import (
    ExperimentDatabase,
)


def main():

    print("=" * 55)
    print("ION TRAP SYSTEM - DATABASE FOUNDATION DEMO")
    print("=" * 55)

    # Use a temporary database so the demonstration
    # never modifies real experiment records.
    with TemporaryDirectory() as directory:

        database_path = (
            Path(directory) / "experiments.db"
        )

        with ExperimentDatabase(database_path) as database:

            print("\n[1] Database created")
            print("Path:", database.path)
            print("Connected:", database.is_open)
            print("Schema version:", database.schema_version)

            # ------------------------------------------
            # Inspect the tables.
            # ------------------------------------------

            with database.transaction() as connection:

                tables = connection.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                    ORDER BY name
                    """
                ).fetchall()

                print("\n[2] Database tables")

                for table in tables:
                    print(" -", table["name"])

            # ------------------------------------------
            # Insert one synthetic session.
            # ------------------------------------------

            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            with database.transaction() as connection:

                connection.execute(
                    """
                    INSERT INTO sessions (
                        session_id,
                        operator,
                        mode,
                        started_at,
                        notes
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "S001",
                        "Test Researcher",
                        "SIMULATED",
                        timestamp,
                        "Database demonstration",
                    ),
                )

            print("\n[3] Synthetic session recorded")

            # ------------------------------------------
            # Retrieve the session.
            # ------------------------------------------

            with database.transaction() as connection:

                session = connection.execute(
                    """
                    SELECT *
                    FROM sessions
                    WHERE session_id = ?
                    """,
                    ("S001",),
                ).fetchone()

                print(dict(session))

            # ------------------------------------------
            # Test foreign-key enforcement.
            # ------------------------------------------

            import sqlite3

            try:
                with database.transaction() as connection:

                    connection.execute(
                        """
                        INSERT INTO attempts (
                            attempt_id,
                            session_id,
                            started_at
                        )
                        VALUES (?, ?, ?)
                        """,
                        (
                            "A001",
                            "NONEXISTENT_SESSION",
                            timestamp,
                        ),
                    )

            except sqlite3.IntegrityError:
                print(
                    "\n[4] Invalid relationship rejected"
                )

            # ------------------------------------------
            # Test transaction rollback.
            # ------------------------------------------

            try:
                with database.transaction() as connection:

                    connection.execute(
                        """
                        INSERT INTO sessions (
                            session_id,
                            operator,
                            mode,
                            started_at
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            "ROLLBACK_TEST",
                            "Test Researcher",
                            "SIMULATED",
                            timestamp,
                        ),
                    )

                    raise RuntimeError(
                        "Simulated transaction failure"
                    )

            except RuntimeError:
                print("\n[5] Transaction rolled back")

            with database.transaction() as connection:

                result = connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM sessions
                    WHERE session_id = ?
                    """,
                    ("ROLLBACK_TEST",),
                ).fetchone()

                assert result[0] == 0

                print("Rollback verified: PASS")

        # ----------------------------------------------
        # Reopen to verify persistence.
        # ----------------------------------------------

        with ExperimentDatabase(database_path) as database:

            with database.transaction() as connection:

                result = connection.execute(
                    "SELECT COUNT(*) FROM sessions"
                ).fetchone()

                assert result[0] == 1

                print("\n[6] Persistence verified: PASS")
                print("Saved sessions:", result[0])

    print("\nDatabase foundation demonstration complete.")


if __name__ == "__main__":
    main()
