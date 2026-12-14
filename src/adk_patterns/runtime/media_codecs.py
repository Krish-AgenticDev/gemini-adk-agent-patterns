"""Multimodal binary, image, and PDF payload preparation helpers."""

import base64
import io
from typing import Any, Dict, List
import pdf2image
from pypdf import PdfReader


class MediaCodecHelper:
    """Converts uploaded images and PDFs into Gemini-compatible parts or extracted text."""

    @staticmethod
    def encode_uploaded_image(uploaded_artifact: Any) -> List[Dict[str, Any]]:
        if uploaded_artifact is None:
            raise ValueError("An image file must be supplied before encoding.")
        raw_bytes = uploaded_artifact.getvalue()
        return [
            {
                "mime_type": uploaded_artifact.type,
                "data": raw_bytes,
            }
        ]

    @staticmethod
    def rasterize_pdf_first_page(uploaded_pdf: Any) -> List[Dict[str, Any]]:
        if uploaded_pdf is None:
            raise ValueError("A PDF document must be supplied before rasterization.")
        rendered_pages = pdf2image.convert_from_bytes(uploaded_pdf.read())
        cover_page = rendered_pages[0]

        buffer = io.BytesIO()
        cover_page.save(buffer, format="JPEG")
        encoded_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return [
            {
                "mime_type": "image/jpeg",
                "data": encoded_b64,
            }
        ]

    @staticmethod
    def extract_pdf_corpus(pdf_streams: List[Any]) -> str:
        collected_pages: List[str] = []
        for stream in pdf_streams:
            reader = PdfReader(stream)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    collected_pages.append(page_text)
        return "\n".join(collected_pages)
