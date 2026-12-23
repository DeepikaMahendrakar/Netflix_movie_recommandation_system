import streamlit as st
import pickle
import os
import gdown

st.title("Netflix SVD Model Loading Test")

FILE_ID = "1Nki_26Oujwm57Gx2H0Gx9WkfI8noo5uI"
MODEL_PATH = "final_svd.pkl"

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        st.info("Downloading trained model...")

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        result = gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

        if result is None:
            raise Exception("Model download failed")

    st.info("Loading trained SVD model...")

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


try:
    model = load_model()

    st.success("SVD model loaded successfully!")

    st.write("Users:", model.trainset.n_users)
    st.write("Movies:", model.trainset.n_items)
    st.write("Ratings:", model.trainset.n_ratings)
    st.write("Global Mean:", model.trainset.global_mean)

except Exception as e:

    st.error("Model loading failed!")
    st.exception(e)
