import streamlit as st
import pickle
import os
import gdown

st.title("Netflix Model Diagnostic")

FILE_ID = "1Nki_26Oujwm57Gx2H0Gx9WkfI8noo5uI"
MODEL_PATH = "/tmp/final_svd.pkl"

# Step 1: Download
if not os.path.exists(MODEL_PATH):

    st.info("STEP 1: Downloading model...")

    url = f"https://drive.google.com/uc?id={FILE_ID}"

    result = gdown.download(
        url,
        MODEL_PATH,
        quiet=False
    )

    if result is None:
        st.error("Download failed!")
        st.stop()

st.success("STEP 1 COMPLETED: Model downloaded!")

# Step 2: Verify file
size = os.path.getsize(MODEL_PATH) / (1024 * 1024)

st.write(f"Model size: {size:.2f} MB")

# Step 3: Load model
st.info("STEP 2: Loading SVD model into memory...")

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    st.success("STEP 2 COMPLETED: Model loaded!")

    st.write("Users:", model.trainset.n_users)
    st.write("Movies:", model.trainset.n_items)
    st.write("Ratings:", model.trainset.n_ratings)

except Exception as e:
    st.error("Model loading failed!")
    st.exception(e)
