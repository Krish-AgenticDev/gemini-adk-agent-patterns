"""Streamlit console for Pattern 02: Multi-PDF Grounded RAG Agent."""

import streamlit as st
from adk_patterns.agents.document_rag.grounded_qa_agent import DocumentGroundedQaAgent

st.set_page_config(page_title="ADK Pattern 02 - Multi-PDF RAG", layout="wide")
st.title("Pattern 02: Multi-Document Grounded Q&A Agent")

agent = DocumentGroundedQaAgent()

with st.sidebar:
    st.subheader("Corpus Ingestion")
    uploads = st.file_uploader("Upload PDF Documents", accept_multiple_files=True, type=["pdf"])
    if st.button("Index Corpus", type="primary") and uploads:
        with st.spinner("Extracting and indexing vector segments..."):
            chunk_total = agent.ingest_pdfs(uploads)
        st.success(f"Indexed {chunk_total} semantic chunks.")

inquiry = st.text_input("Query the Indexed Corpus")
if inquiry:
    st.markdown(agent.query(inquiry))
