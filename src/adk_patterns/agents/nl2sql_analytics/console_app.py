"""Streamlit console for Pattern 07: Natural Language to SQL Agent."""

import streamlit as st
from adk_patterns.agents.nl2sql_analytics.schema_bootstrap import AcademicDatabaseSeeder
from adk_patterns.agents.nl2sql_analytics.sql_synthesis_agent import NaturalLanguageSqlAgent

st.set_page_config(page_title="ADK Pattern 07 - NL2SQL Analytics", layout="wide")
st.title("Pattern 07: Natural-Language-to-SQL Analytics Agent")

if st.sidebar.button("Seed Sample SQLite DB"):
    AcademicDatabaseSeeder.initialize_database()
    st.sidebar.success("Created academic_records.db")

question = st.text_input("Ask a question about the ENROLLMENTS table")
if st.button("Generate & Execute SQL") and question:
    sql_text, records = NaturalLanguageSqlAgent().ask_database(question)
    st.code(sql_text, language="sql")
    st.write(records)
