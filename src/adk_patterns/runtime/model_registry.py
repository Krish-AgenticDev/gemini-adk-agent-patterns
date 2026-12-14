"""Unified Gemini SDK client factory for text, streaming dialogue, and vision."""

from typing import Optional
import google.generativeai as genai

from adk_patterns.runtime.env_config import get_runtime_settings


class GeminiClientFactory:
    """Initializes and vends configured Google Gemini generative model instances."""

    _configured: bool = False

    @classmethod
    def ensure_configured(cls) -> None:
        if not cls._configured:
            cfg = get_runtime_settings()
            genai.configure(api_key=cfg.gemini_api_key)
            cls._configured = True

    @classmethod
    def build_model(cls, model_id: Optional[str] = None) -> genai.GenerativeModel:
        cls.ensure_configured()
        cfg = get_runtime_settings()
        return genai.GenerativeModel(model_id or cfg.default_text_model)

    @classmethod
    def build_flash_model(cls) -> genai.GenerativeModel:
        cfg = get_runtime_settings()
        return cls.build_model(cfg.default_flash_model)
