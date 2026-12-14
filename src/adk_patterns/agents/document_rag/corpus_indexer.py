"""Local FAISS vector store builder and retriever using Gemini embeddings."""

from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from adk_patterns.runtime.env_config import get_runtime_settings
from adk_patterns.runtime.media_codecs import MediaCodecHelper


class FaissCorpusIndexer:
    """Segments PDF text streams and persists local FAISS vector indexes."""

    DEFAULT_INDEX_DIR = "adk_faiss_store"

    def __init__(self, chunk_size: int = 8000, chunk_overlap: int = 800) -> None:
        cfg = get_runtime_settings()
        self._embedder = GoogleGenerativeAIEmbeddings(
            model=cfg.default_embedding_model,
            google_api_key=cfg.gemini_api_key,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def build_and_persist(self, pdf_streams: List[object], index_dir: str = DEFAULT_INDEX_DIR) -> int:
        raw_corpus = MediaCodecHelper.extract_pdf_corpus(pdf_streams)
        segments = self._splitter.split_text(raw_corpus)
        if not segments:
            return 0
        index = FAISS.from_texts(segments, embedding=self._embedder)
        index.save_local(index_dir)
        return len(segments)

    def similarity_lookup(self, question: str, index_dir: str = DEFAULT_INDEX_DIR, k: int = 4) -> List[Document]:
        store = FAISS.load_local(
            index_dir,
            self._embedder,
            allow_dangerous_deserialization=True,
        )
        return store.similarity_search(question, k=k)
