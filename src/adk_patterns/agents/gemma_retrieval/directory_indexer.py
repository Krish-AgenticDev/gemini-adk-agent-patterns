"""Directory PDF ingestion and FAISS indexing for Gemma retrieval workflows."""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from adk_patterns.runtime.env_config import get_runtime_settings


class DirectoryFaissBuilder:
    """Loads PDFs from a target directory and builds an in-memory FAISS index."""

    def __init__(self, corpus_dir: str = "./corpus_docs", max_docs: int = 20) -> None:
        self.corpus_dir = corpus_dir
        self.max_docs = max_docs

    def build_index(self) -> FAISS:
        cfg = get_runtime_settings()
        embedder = GoogleGenerativeAIEmbeddings(
            model=cfg.default_embedding_model,
            google_api_key=cfg.gemini_api_key,
        )
        raw_docs = PyPDFDirectoryLoader(self.corpus_dir).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunked_docs = splitter.split_documents(raw_docs[: self.max_docs])
        return FAISS.from_documents(chunked_docs, embedder)
