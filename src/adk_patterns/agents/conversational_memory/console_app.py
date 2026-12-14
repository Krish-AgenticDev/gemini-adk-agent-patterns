"""Streamlit console for Pattern 01: Conversational Memory & Multimodal Inspection."""

from PIL import Image
import streamlit as st

from adk_patterns.agents.conversational_memory.dialogue_agents import (
    DirectSynthesisAgent,
    MultimodalVisualInspectorAgent,
    StatefulStreamingDialogueAgent,
)

st.set_page_config(page_title="ADK Pattern 01 - Conversational & Vision", layout="wide")
st.title("Pattern 01: Conversational Memory & Multimodal Inspection")

mode = st.sidebar.radio(
    "Agent Mode",
    ("Streaming Multi-Turn Chat", "Single-Turn Synthesis", "Visual Inspector"),
)

if "dialogue_agent" not in st.session_state:
    st.session_state.dialogue_agent = StatefulStreamingDialogueAgent()
if "dialogue_log" not in st.session_state:
    st.session_state.dialogue_log = []

if mode == "Streaming Multi-Turn Chat":
    for role_label, utterance in st.session_state.dialogue_log:
        with st.chat_message(role_label):
            st.markdown(utterance)

    if prompt := st.chat_input("Continue the conversation..."):
        st.session_state.dialogue_log.append(("user", prompt))
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            reply_buffer = []
            placeholder = st.empty()
            for token_chunk in st.session_state.dialogue_agent.send_stream(prompt):
                reply_buffer.append(token_chunk)
                placeholder.markdown("".join(reply_buffer))
            st.session_state.dialogue_log.append(("assistant", "".join(reply_buffer)))

elif mode == "Single-Turn Synthesis":
    user_query = st.text_area("Prompt", placeholder="Enter a reasoning prompt...")
    if st.button("Execute Agent"):
        agent = DirectSynthesisAgent()
        st.markdown(agent.ask(user_query))

else:
    instruction = st.text_input("Visual Analysis Instruction")
    upload = st.file_uploader("Upload Image Artifact", type=["png", "jpg", "jpeg"])
    if upload:
        pil_img = Image.open(upload)
        st.image(pil_img, use_container_width=True)
        if st.button("Inspect Visual Content"):
            inspector = MultimodalVisualInspectorAgent()
            st.markdown(inspector.inspect(pil_img, instruction))
