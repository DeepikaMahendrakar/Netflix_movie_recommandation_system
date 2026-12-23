import streamlit as st
import pickle
import os

st.title("Netflix SVD Model Loading Test")

MODEL_PATH = "/tmp/final_svd.pkl"

try:
    st.info("Loading trained SVD model...")

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    st.success("SVD model loaded successfully!")

    st.write("Number of users:", model.trainset.n_users)
    st.write("Number of movies:", model.trainset.n_items)
    st.write("Number of ratings:", model.trainset.n_ratings)
    st.write("Global mean:", model.trainset.global_mean)

except Exception as e:
    st.error("Model loading failed!")
    st.exception(e)
