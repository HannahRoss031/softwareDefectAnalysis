"""Run w/ - streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="JM1 Defect Prediction", layout="wide")

pg = st.navigation([
    st.Page("overview.py", title="Overview", default=True),
    st.Page("pages/cleaningData.py", title="1 · Cleaning the Data"),
    st.Page("pages/exploringRelations.py", title="2 · Exploring Relations"),
    st.Page("pages/trainingModels.py", title="3 · Training Models"),
    st.Page("pages/evaluatingModels.py", title="4 · Evaluating Models"),
    st.Page("pages/interpretRes.py", title="5 · Interpreting Results"),
])

pg.run()