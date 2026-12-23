import streamlit as st

st.title("Netflix ML Dependency Test")

try:
    import pandas as pd
    st.success("Pandas imported successfully")

    import numpy as np
    st.success(f"NumPy imported: {np.__version__}")

    import gdown
    st.success("Gdown imported successfully")

    from surprise import SVD
    st.success("Scikit-Surprise imported successfully")

except Exception as e:
    st.error("Dependency error detected")
    st.exception(e)
