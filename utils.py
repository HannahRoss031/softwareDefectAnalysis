"""Shared helpers used by every page. Keep data loading and model code here
so each page file only has to worry about presentation."""
import pandas as pd
import streamlit as st

URL = ("https://raw.githubusercontent.com/ApoorvaKrisna/"
       "NASA-promise-dataset-repository/main/jm1.csv")
RANDOM_STATE = 42


@st.cache_data
def load_raw():
    """Raw JM1 with '?' converted to NaN."""
    return pd.read_csv(URL, na_values=["?"])
