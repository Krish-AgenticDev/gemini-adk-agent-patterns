"""SQLite schema initializer and sample dataset seeder for NL2SQL pattern."""

import sqlite3
from typing import List, Tuple


class AcademicDatabaseSeeder:
    """Provisions a local SQLite database with sample student enrollment records."""

    SAMPLE_RECORDS: List[Tuple[str, str, str, int]] = [
        ("Aarav", "Data Engineering", "A", 92),
        ("Elena", "Data Engineering", "B", 98),
        ("Marcus", "Applied AI", "A", 88),
        ("Priya", "Cloud DevOps", "A", 79),
        ("Liam", "Cloud DevOps", "B", 64),
    ]

    @classmethod
    def initialize_database(cls, db_path: str = "academic_records.db") -> None:
        conn = sqlite3.connect(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS ENROLLMENTS (
                    FULL_NAME VARCHAR(50),
                    TRACK VARCHAR(50),
                    COHORT VARCHAR(10),
                    SCORE INT
                );
                """
            )
            cursor.executemany(
                "INSERT INTO ENROLLMENTS (FULL_NAME, TRACK, COHORT, SCORE) VALUES (?, ?, ?, ?);",
                cls.SAMPLE_RECORDS,
            )
            conn.commit()
        finally:
            conn.close()


if __name__ == "__main__":
    AcademicDatabaseSeeder.initialize_database()
