"""Reference demonstrations across Gemini model variants and embedding APIs."""

from typing import Dict, List
import google.generativeai as genai
from PIL import Image

from adk_patterns.runtime.env_config import get_runtime_settings
from adk_patterns.runtime.model_registry import GeminiClientFactory


class GeminiCapabilityExplorer:
    """Demonstrates text synthesis, multimodal reasoning, multi-turn memory, and embeddings."""

    def __init__(self) -> None:
        GeminiClientFactory.ensure_configured()
        self._cfg = get_runtime_settings()

    def generate_text(self, prompt_text: str, model_id: str = "gemini-1.5-pro") -> str:
        model = GeminiClientFactory.build_model(model_id)
        return model.generate_content(prompt_text).text

    def generate_from_image(self, image_path: str, prompt_text: str) -> str:
        model = GeminiClientFactory.build_flash_model()
        with Image.open(image_path) as img:
            return model.generate_content([prompt_text, img]).text

    def run_dialogue_sequence(self, turns: List[str]) -> List[Dict[str, str]]:
        model = GeminiClientFactory.build_flash_model()
        session = model.start_chat(history=[])
        transcript: List[Dict[str, str]] = []
        for utterance in turns:
            reply = session.send_message(utterance).text
            transcript.append({"user": utterance, "assistant": reply})
        return transcript

    def compute_embedding(self, text_value: str) -> List[float]:
        response = genai.embed_content(
            model=self._cfg.default_embedding_model,
            content=text_value,
        )
        return response["embedding"]


if __name__ == "__main__":
    explorer = GeminiCapabilityExplorer()
    print(explorer.generate_text("Summarize three core patterns in autonomous agent design."))
