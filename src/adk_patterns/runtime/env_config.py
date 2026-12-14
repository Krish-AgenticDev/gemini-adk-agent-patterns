"""Centralized environment credential loader for ADK agent patterns."""

from dataclasses import dataclass
from functools import lru_cache
import os
from dotenv import load_dotenv

load_dotenv()


def _resolve_env(*candidates: str, fallback: str = "") -> str:
    for key in candidates:
        val = os.getenv(key)
        if val:
            return val
    return fallback


@dataclass(frozen=True)
class AdkRuntimeSettings:
    """Immutable settings container across all Gemini ADK agent modules."""

    gemini_api_key: str
    groq_api_key: str
    serper_api_key: str
    huggingface_token: str
    default_text_model: str = "gemini-1.5-pro"
    default_flash_model: str = "gemini-1.5-flash"
    default_embedding_model: str = "models/embedding-001"


@lru_cache(maxsize=1)
def get_runtime_settings() -> AdkRuntimeSettings:
    """Load and cache environment configuration."""
    return AdkRuntimeSettings(
        gemini_api_key=_resolve_env("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        groq_api_key=_resolve_env("GROQ_API_KEY"),
        serper_api_key=_resolve_env("SERPER_API_KEY"),
        huggingface_token=_resolve_env("HUGGINGFACE_TOKEN", "HUGGINGFACEHUB_API_TOKEN"),
    )
