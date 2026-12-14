"""Streamlit console for Pattern 08: Video Transcript Summarization Agent."""

import streamlit as st
from adk_patterns.agents.video_transcript.transcript_summarizer_agent import YoutubeTranscriptAgent

st.set_page_config(page_title="ADK Pattern 08 - Video Transcript Agent", layout="wide")
st.title("Pattern 08: Video Transcript Summarization Agent")

url_input = st.text_input("YouTube Video URL")
if url_input:
    vid = YoutubeTranscriptAgent.parse_video_identifier(url_input)
    if vid:
        st.image(f"https://img.youtube.com/vi/{vid}/0.jpg", use_container_width=True)

if st.button("Generate Executive Notes") and url_input:
    summary = YoutubeTranscriptAgent().summarize_video(url_input)
    st.markdown(summary)
