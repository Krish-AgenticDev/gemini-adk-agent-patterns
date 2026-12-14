"""Conversational, streaming, and multimodal Gemini ADK agent implementations."""

from typing import Any, Iterator, Optional
from PIL import Image

from adk_patterns.runtime.model_registry import GeminiClientFactory


class DirectSynthesisAgent:
    """Stateless single-turn reasoning agent."""

    def __init__(self, model_id: Optional[str] = None) -> None:
        self._model = GeminiClientFactory.build_model(model_id)

    def ask(self, prompt_text: str) -> str:
        outcome = self._model.generate_content(prompt_text)
        return outcome.text


class StatefulStreamingDialogueAgent:
    """Multi-turn conversational agent maintaining Gemini SDK chat history."""

    def __init__(self, model_id: Optional[str] = None) -> None:
        self._model = GeminiClientFactory.build_model(model_id)
        self._session = self._model.start_chat(history=[])

    def send_stream(self, user_turn: str) -> Iterator[str]:
        stream = self._session.send_message(user_turn, stream=True)
        for segment in stream:
            if getattr(segment, "text", None):
                yield segment.text

    @property
    def transcript(self) -> Any:
        return self._session.history


class MultimodalVisualInspectorAgent:
    """Inspects PIL image payloads with optional natural-language instructions."""

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_flash_model()

    def inspect(self, image_obj: Image.Image, instruction: str = "") -> str:
        payload = [instruction, image_obj] if instruction.strip() else [image_obj]
        outcome = self._model.generate_content(payload)
        return outcome.text
