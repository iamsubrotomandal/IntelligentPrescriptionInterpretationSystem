"""
Streamlit UI for Automated Prescription Interpretation System (APIS)
Three screens: Landing Page, Prescribed Drugs List, Analysis Report
"""


import streamlit as st
from PIL import Image
import pandas as pd
import numpy as np
import sys
import os

# Add backend path if needed
BACKEND_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../PRINSY/src/models'))
if BACKEND_PATH not in sys.path:
    sys.path.append(BACKEND_PATH)

from trocr_model import TrOCRModel

# --- Screen 1: Landing Page ---
def landing_page():
    st.title("Automated Prescription Interpretation System")
    st.header(":pill: Upload Prescription Image")
    uploaded_file = st.file_uploader("Choose Image", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Preview", use_container_width=True)
        if st.button("Process Image", type="primary"):
            # Convert PIL image to numpy array
            img_array = np.array(image)
            # Load TrOCR model if not already loaded
            if "trocr_model" not in st.session_state:
                with st.spinner("Loading TrOCR model..."):
                    st.session_state["trocr_model"] = TrOCRModel()
            trocr = st.session_state["trocr_model"]
            # Run prediction
            with st.spinner("Processing prescription image..."):
                try:
                    text, confidence = trocr.predict_text(img_array)
                except Exception as e:
                    st.error(f"TrOCR error: {e}")
                    text, confidence = "", 0.0
            # Example: extract drugs (replace with your own extraction logic)
            drugs = [
                {"Drug": "Aspirin", "Pharmaceutical Company": "Bayer Aspirin"},
                {"Drug": "Acetaminophen", "Pharmaceutical Company": "Mapap"},
                {"Drug": "Ibuprofen", "Pharmaceutical Company": "Advil"},
            ]
            details = [
                {"Drug": "Aspirin", "Composition": "Acetylsalicylic Acid", "Ailment": "Pain, Inflammation", "Symptoms": "Headache, Arthritis, Heart attack prevention", "Age Restriction": "Not recommended for children under 12", "Dosage": "4/day"},
                {"Drug": "Acetaminophen", "Composition": "Acetaminophen", "Ailment": "Pain, Fever", "Symptoms": "Headache, Body pain, Fever", "Age Restriction": "Adults and children over 6 years", "Dosage": "4/day"},
                {"Drug": "Ibuprofen", "Composition": "Ibuprofen", "Ailment": "Pain, Inflammation", "Symptoms": "Headache, Muscle pain, Arthritis", "Age Restriction": "Adults and children over 6 months", "Dosage": "3/day"},
            ]
            analysis = [
                {"Input": "fAsperent", "CNN-RNN": "0.44", "TrOCR": "fAsperent", "Fuzzy Corrected": "asperen .", "Final Output": "Aspirin"},
                {"Input": "IAretaminaphanI", "CNN-RNN": "0.01", "TrOCR": "IAretaminaphanI", "Fuzzy Corrected": "acetaminophen .", "Final Output": "Acetaminophen"},
                {"Input": "Ibuprofent", "CNN-RNN": "0.16", "TrOCR": "Ibuprofent", "Fuzzy Corrected": "ibuprofen .", "Final Output": "Ibuprofen"},
            ]
            # Store results in session state
            st.session_state["screen"] = "drugs_list"
            st.session_state["uploaded_image"] = uploaded_file
            st.session_state["trocr_text"] = text
            st.session_state["trocr_confidence"] = confidence
            st.session_state["drugs"] = drugs
            st.session_state["details"] = details
            st.session_state["analysis"] = analysis
            st.experimental_rerun()

# --- Screen 2: Prescribed Drugs List ---
def drugs_list_screen():
    st.title("Prescribed Drugs List")
    st.subheader("The Prescribed Drugs are:")
    drugs = st.session_state.get("drugs", [])
    st.table(pd.DataFrame(drugs))

    st.subheader("Additional Drug Details:")
    details = st.session_state.get("details", [])
    st.table(pd.DataFrame(details))

    st.markdown("**Extracted Text:**")
    st.code(st.session_state.get("trocr_text", ""))
    st.markdown(f"**Confidence:** {st.session_state.get('trocr_confidence', 0.0):.2f}")

    if st.button("Process Another Prescription"):
        st.session_state["screen"] = "landing"
        st.experimental_rerun()

    if st.button("View Analysis Report"):
        st.session_state["screen"] = "analysis"
        st.experimental_rerun()

# --- Screen 3: Analysis Report ---
def analysis_report_screen():
    st.title("Analysis Report")
    st.subheader("Model Analysis Table")
    data = st.session_state.get("analysis", [])
    st.table(pd.DataFrame(data))
    if st.button("Back to Drugs List"):
        st.session_state["screen"] = "drugs_list"
        st.experimental_rerun()

# --- Main App Logic ---
def main():
    if "screen" not in st.session_state:
        st.session_state["screen"] = "landing"
    if st.session_state["screen"] == "landing":
        landing_page()
    elif st.session_state["screen"] == "drugs_list":
        drugs_list_screen()
    elif st.session_state["screen"] == "analysis":
        analysis_report_screen()

if __name__ == "__main__":
    main()
