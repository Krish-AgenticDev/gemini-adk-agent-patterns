"""Dual-mode Resume ATS evaluation agents (rasterized visual + structured JSON)."""

from typing import Any
from adk_patterns.runtime.media_codecs import MediaCodecHelper
from adk_patterns.runtime.model_registry import GeminiClientFactory


class VisualResumeEvaluatorAgent:
    """Evaluates rasterized PDF resumes against target role descriptions."""

    HR_REVIEW_DIRECTIVE = (
        "You are a Principal Technical Recruiter. Compare the candidate resume image against the job specification "
        "and provide a balanced executive summary covering role fit, core strengths, and capability gaps."
    )

    ATS_SCORING_DIRECTIVE = (
        "You are an automated Applicant Tracking System evaluator. Score how closely the candidate resume aligns "
        "with the target job description. Present: (1) Estimated Alignment Percentage, (2) Missing Competencies/Keywords, "
        "and (3) Concise Recommendation."
    )

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_flash_model()

    def review_alignment(self, pdf_stream: Any, job_description: str, scoring_mode: bool = False) -> str:
        pdf_parts = MediaCodecHelper.rasterize_pdf_first_page(pdf_stream)
        directive = self.ATS_SCORING_DIRECTIVE if scoring_mode else self.HR_REVIEW_DIRECTIVE
        outcome = self._model.generate_content([directive, pdf_parts[0], job_description])
        return outcome.text


class StructuredJsonAtsAgent:
    """Extracts PDF text and emits machine-readable JSON alignment telemetry."""

    JSON_PROMPT_TEMPLATE = (
        "Act as an enterprise ATS ranking engine specializing in software engineering, cloud, and data roles.\n"
        "Compare the candidate resume against the job description and respond strictly with a single JSON string:\n"
        '{{"role_match_percent": "", "missing_keywords": [], "candidate_summary": ""}}\n\n'
        "RESUME TEXT:\n{resume_text}\n\n"
        "JOB DESCRIPTION:\n{job_description}"
    )

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_model()

    def evaluate_structured(self, pdf_stream: Any, job_description: str) -> str:
        resume_text = MediaCodecHelper.extract_pdf_corpus([pdf_stream])
        rendered_prompt = self.JSON_PROMPT_TEMPLATE.format(
            resume_text=resume_text,
            job_description=job_description,
        )
        outcome = self._model.generate_content(rendered_prompt)
        return outcome.text
