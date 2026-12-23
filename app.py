import streamlit as st
import os
import gdown

st.title("Netflix Model Download Test")

FILE_ID = "1Nki_26Oujwm57Gx2H0Gx9WkfI8noo5uI"
MODEL_PATH = "final_svd.pkl"

try:
    if not os.path.exists(MODEL_PATH):

        st.info("Downloading trained model...")

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        result = gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

        if result is None:
            raise Exception("Google Drive download failed.")

    size = os.path.getsize(MODEL_PATH) / (1024 * 1024)

    st.success("Model downloaded successfully!")
    st.write(f"Model size: {size:.2f} MB")

except Exception as e:
    st.error("Model download failed!")
    st.exception(e)
