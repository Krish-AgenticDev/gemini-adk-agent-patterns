"""Natural-language-to-SQL synthesis and read-only SQLite execution agent."""

import sqlite3
from typing import List, Tuple
from adk_patterns.runtime.model_registry import GeminiClientFactory


class NaturalLanguageSqlAgent:
    """Translates plain-English analytical questions into SQLite queries and runs them."""

    SQL_SYSTEM_SPEC = (
        "You translate English analytical questions into valid SQLite SELECT queries.\n"
        "Target table: ENROLLMENTS with columns (FULL_NAME, TRACK, COHORT, SCORE).\n"
        "Examples:\n"
        "- 'How many learners are enrolled?' -> SELECT COUNT(*) FROM ENROLLMENTS;\n"
        "- 'List learners in Data Engineering' -> SELECT * FROM ENROLLMENTS WHERE TRACK = 'Data Engineering';\n"
        "Return ONLY raw SQL without markdown fences or extra commentary."
    )

    def __init__(self, db_path: str = "academic_records.db") -> None:
        self.db_path = db_path
        self._model = GeminiClientFactory.build_model()

    def synthesize_sql(self, natural_question: str) -> str:
        outcome = self._model.generate_content([self.SQL_SYSTEM_SPEC, natural_question])
        return outcome.text.strip()

    def execute_query(self, sql_statement: str) -> List[Tuple]:
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(sql_statement)
            return cursor.fetchall()
        finally:
            conn.close()

    def ask_database(self, natural_question: str) -> Tuple[str, List[Tuple]]:
        generated_sql = self.synthesize_sql(natural_question)
        rows = self.execute_query(generated_sql)
        return generated_sql, rows
