"""Grounded multi-document QA synthesizer built on Gemini and LangChain."""

from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from adk_patterns.agents.document_rag.corpus_indexer import FaissCorpusIndexer
from adk_patterns.runtime.env_config import get_runtime_settings


class DocumentGroundedQaAgent:
    """Answers complex queries strictly from retrieved FAISS PDF passages."""

    GROUNDING_INSTRUCTION = (
        "You are an autonomous document analyst. Synthesize a thorough, factual answer "
        "using ONLY the reference passages below. If the evidence does not cover the inquiry, "
        'state explicitly: "The indexed documents do not contain information to answer this inquiry."\n\n'
        "REFERENCE PASSAGES:\n{context}\n\n"
        "INQUIRY:\n{question}\n\n"
        "GROUNDED RESPONSE:"
    )

    def __init__(self) -> None:
        cfg = get_runtime_settings()
        self._indexer = FaissCorpusIndexer()
        self._llm = ChatGoogleGenerativeAI(
            model=cfg.default_text_model,
            temperature=0.25,
            google_api_key=cfg.gemini_api_key,
        )
        prompt = PromptTemplate(
            template=self.GROUNDING_INSTRUCTION,
            input_variables=["context", "question"],
        )
        self._qa_chain = load_qa_chain(self._llm, chain_type="stuff", prompt=prompt)

    def ingest_pdfs(self, pdf_streams: list) -> int:
        return self._indexer.build_and_persist(pdf_streams)

    def query(self, question: str) -> str:
        passages = self._indexer.similarity_lookup(question)
        result = self._qa_chain(
            {"input_documents": passages, "question": question},
            return_only_outputs=True,
        )
        return result.get("output_text", "")
