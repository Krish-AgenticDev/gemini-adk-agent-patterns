"""Streamlit console for Pattern 04: Multilingual Invoice Intelligence."""

from PIL import Image
import streamlit as st
from adk_patterns.agents.invoice_intelligence.invoice_parser_agent import MultilingualInvoiceAgent

st.set_page_config(page_title="ADK Pattern 04 - Invoice Intelligence", layout="wide")
st.title("Pattern 04: Multilingual Invoice Extraction Agent")

query_text = st.text_input("Extraction Request", placeholder="e.g., Extract invoice number, vendor, and total due")
uploaded = st.file_uploader("Upload Invoice Image", type=["png", "jpg", "jpeg"])

if uploaded:
    st.image(Image.open(uploaded), use_container_width=True)

if st.button("Extract Invoice Data") and uploaded:
    agent = MultilingualInvoiceAgent()
    st.markdown(agent.analyze_invoice(uploaded, query_text))
