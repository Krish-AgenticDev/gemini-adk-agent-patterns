"""Streamlit console for Pattern 03: Directory Document Q&A with Gemma/Groq."""

import streamlit as st
from adk_patterns.agents.gemma_retrieval.directory_indexer import DirectoryFaissBuilder
from adk_patterns.agents.gemma_retrieval.gemma_groq_agent import GemmaContextSynthesisAgent

st.set_page_config(page_title="ADK Pattern 03 - Gemma Document Q&A", layout="wide")
st.title("Pattern 03: Gemma Retrieval-Augmented Q&A Agent")

corpus_folder = st.sidebar.text_input("Corpus Directory", value="./corpus_docs")
if st.sidebar.button("Build Vector Index"):
    with st.spinner("Embedding directory documents..."):
        st.session_state.gemma_index = DirectoryFaissBuilder(corpus_dir=corpus_folder).build_index()
    st.sidebar.success("Vector index initialized.")

question = st.text_input("Ask a question across the indexed folder")
if question and "gemma_index" in st.session_state:
    agent = GemmaContextSynthesisAgent()
    outcome = agent.answer(st.session_state.gemma_index, question)
    st.markdown(outcome["reply"])
    st.caption(f"Synthesis latency: {outcome['latency_ms']} ms")
    with st.expander("Matched Passages"):
        for doc in outcome["passages"]:
            st.write(doc.page_content)
            st.divider()
