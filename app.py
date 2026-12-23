import streamlit as st
import os
import gdown

st.title("Netflix Model Download Test")

FILE_ID = "1Nki_26Oujwm57Gx2H0Gx9WkfI8noo5uI"
MODEL_PATH = "/tmp/final_svd.pkl"

@st.cache_resource
def download_model():

    url = f"https://drive.google.com/uc?id={FILE_ID}"

    result = gdown.download(
        url,
        MODEL_PATH,
        quiet=False
    )

    if result is None:
        raise Exception("Download failed")

    return os.path.getsize(MODEL_PATH)

try:
    size = download_model()

    st.success("Download completed!")
    st.write(f"Downloaded size: {size / (1024 * 1024):.2f} MB")

except Exception as e:
    st.exception(e)
