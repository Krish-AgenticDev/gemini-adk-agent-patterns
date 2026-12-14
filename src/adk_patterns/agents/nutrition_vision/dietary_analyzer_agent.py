"""Visual meal inspection and caloric breakdown agent using Gemini Flash."""

from typing import Any
from adk_patterns.runtime.media_codecs import MediaCodecHelper
from adk_patterns.runtime.model_registry import GeminiClientFactory


class DietaryVisionAgent:
    """Identifies meal components from food photography and estimates caloric totals."""

    NUTRITION_DIRECTIVE = (
        "Act as a clinical nutrition analyst. Identify every visible dish or ingredient in the meal image, "
        "estimate individual calorie counts, and summarize total caloric intake in a numbered list:\n"
        "1. Dish/Item - estimated kcal\n"
        "2. Dish/Item - estimated kcal\n"
        "Total Estimated Intake: <sum> kcal"
    )

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_flash_model()

    def evaluate_meal(self, uploaded_photo: Any, extra_notes: str = "") -> str:
        image_parts = MediaCodecHelper.encode_uploaded_image(uploaded_photo)
        outcome = self._model.generate_content(
            [self.NUTRITION_DIRECTIVE, image_parts[0], extra_notes]
        )
        return outcome.text
