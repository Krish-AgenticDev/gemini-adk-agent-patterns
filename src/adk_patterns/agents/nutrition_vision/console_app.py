"""Streamlit console for Pattern 05: Dietary & Caloric Vision Agent."""

from PIL import Image
import streamlit as st
from adk_patterns.agents.nutrition_vision.dietary_analyzer_agent import DietaryVisionAgent

st.set_page_config(page_title="ADK Pattern 05 - Nutrition Vision", layout="wide")
st.title("Pattern 05: Dietary & Caloric Vision Agent")

notes = st.text_input("Optional Dietary Context", placeholder="e.g., Vegetarian, portion size 300g")
photo = st.file_uploader("Upload Meal Image", type=["png", "jpg", "jpeg"])

if photo:
    st.image(Image.open(photo), use_container_width=True)

if st.button("Compute Caloric Breakdown") and photo:
    agent = DietaryVisionAgent()
    st.markdown(agent.evaluate_meal(photo, notes))
