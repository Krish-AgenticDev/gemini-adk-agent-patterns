"""Streamlit console for Pattern 06: Talent & ATS Evaluation Agents."""

import streamlit as st
from adk_patterns.agents.talent_ats.ats_evaluators import (
    StructuredJsonAtsAgent,
    VisualResumeEvaluatorAgent,
)

st.set_page_config(page_title="ADK Pattern 06 - Talent ATS Agents", layout="wide")
st.title("Pattern 06: Autonomous Talent & ATS Evaluation Agents")

job_desc = st.text_area("Target Job Description")
resume_pdf = st.file_uploader("Upload Candidate Resume (PDF)", type=["pdf"])
evaluator_mode = st.radio(
    "Evaluation Strategy",
    ("Structured JSON Output", "Visual Executive Review", "Visual Alignment Score"),
)

if st.button("Evaluate Candidate") and resume_pdf:
    if evaluator_mode == "Structured JSON Output":
        st.code(StructuredJsonAtsAgent().evaluate_structured(resume_pdf, job_desc), language="json")
    elif evaluator_mode == "Visual Executive Review":
        st.markdown(VisualResumeEvaluatorAgent().review_alignment(resume_pdf, job_desc, scoring_mode=False))
    else:
        st.markdown(VisualResumeEvaluatorAgent().review_alignment(resume_pdf, job_desc, scoring_mode=True))
