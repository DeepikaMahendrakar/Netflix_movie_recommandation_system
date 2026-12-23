import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Netflix Recommendation System",
    page_icon="🎬"
)

st.title("🎬 Netflix Movie Recommendation System")

st.success("Streamlit application is running successfully!")

st.write("Testing application deployment...")
st.write("Pandas version:", pd.__version__)
st.write("NumPy version:", np.__version__)
