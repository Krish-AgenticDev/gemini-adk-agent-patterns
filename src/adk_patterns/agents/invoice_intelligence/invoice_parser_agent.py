"""Multilingual invoice parser agent leveraging Gemini multimodal vision."""

from typing import Any
from adk_patterns.runtime.media_codecs import MediaCodecHelper
from adk_patterns.runtime.model_registry import GeminiClientFactory


class MultilingualInvoiceAgent:
    """Extracts line items, totals, and structured attributes from invoice images."""

    SYSTEM_ROLE = (
        "You are an automated multilingual financial document specialist. "
        "Inspect the provided invoice image carefully and answer the operator's question "
        "with exact amounts, currencies, vendor details, and dates."
    )

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_flash_model()

    def analyze_invoice(self, uploaded_image: Any, operator_question: str) -> str:
        image_parts = MediaCodecHelper.encode_uploaded_image(uploaded_image)
        outcome = self._model.generate_content(
            [self.SYSTEM_ROLE, image_parts[0], operator_question]
        )
        return outcome.text
