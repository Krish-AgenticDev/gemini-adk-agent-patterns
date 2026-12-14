"""High-throughput retrieval-augmented synthesis agent powered by Groq/Gemma."""

import time
from typing import Any, Dict
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from adk_patterns.runtime.env_config import get_runtime_settings


class GemmaContextSynthesisAgent:
    """Executes retrieval chains over a local FAISS index with latency telemetry."""

    PROMPT_SPEC = (
        "Provide a concise, evidence-bound answer using only the context block below.\n\n"
        "<evidence>\n{context}\n</evidence>\n\n"
        "Question: {input}"
    )

    def __init__(self, model_name: str = "gemma2-9b-it") -> None:
        cfg = get_runtime_settings()
        self._llm = ChatGroq(groq_api_key=cfg.groq_api_key, model_name=model_name)
        self._prompt = ChatPromptTemplate.from_template(self.PROMPT_SPEC)

    def answer(self, vector_index: FAISS, query_text: str) -> Dict[str, Any]:
        combine_chain = create_stuff_documents_chain(self._llm, self._prompt)
        retriever = vector_index.as_retriever()
        pipeline = create_retrieval_chain(retriever, combine_chain)

        started = time.perf_counter()
        result = pipeline.invoke({"input": query_text})
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return {
            "reply": result.get("answer", ""),
            "passages": result.get("context", []),
            "latency_ms": round(elapsed_ms, 2),
        }
