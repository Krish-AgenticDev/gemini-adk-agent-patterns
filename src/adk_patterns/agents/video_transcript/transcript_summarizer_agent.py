"""Extracts YouTube closed captions and synthesizes concise executive notes."""

from urllib.parse import parse_qs, urlparse
from youtube_transcript_api import YouTubeTranscriptApi
from adk_patterns.runtime.model_registry import GeminiClientFactory


class YoutubeTranscriptAgent:
    """Fetches video transcripts and generates structured bullet summaries."""

    SUMMARY_DIRECTIVE = (
        "You are a technical media analyst. Summarize the video transcript below into clear, "
        "actionable key takeaways in under 250 words:\n\n"
    )

    def __init__(self) -> None:
        self._model = GeminiClientFactory.build_flash_model()

    @staticmethod
    def parse_video_identifier(video_url: str) -> str:
        parsed = urlparse(video_url)
        query_params = parse_qs(parsed.query)
        if "v" in query_params and query_params["v"]:
            return query_params["v"][0]
        return parsed.path.strip("/").split("/")[-1]

    def fetch_transcript_text(self, video_url: str) -> str:
        video_id = self.parse_video_identifier(video_url)
        entries = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(item["text"] for item in entries)

    def summarize_video(self, video_url: str) -> str:
        transcript = self.fetch_transcript_text(video_url)
        outcome = self._model.generate_content(self.SUMMARY_DIRECTIVE + transcript)
        return outcome.text
