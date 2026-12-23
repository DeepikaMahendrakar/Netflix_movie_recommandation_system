import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import gdown

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Netflix Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Netflix Movie Recommendation System")
st.write("Discover movies recommended just for you!")

# --------------------------------------------------
# GOOGLE DRIVE FILE DETAILS
# --------------------------------------------------

MODEL_ID = "1FyvRrYjIZhkpOTi_k0FO7JdvrxL5tDAG"
RATINGS_ID = "1LEiQJ4k28MCRjxZ6vqmpgFSxY622eALJ"

MODEL_PATH = "light_svd.pkl"
RATINGS_PATH = "rated_items.npz"

# --------------------------------------------------
# DOWNLOAD FILES
# --------------------------------------------------

def download_file(file_id, output_path):

    if not os.path.exists(output_path):

        url = f"https://drive.google.com/uc?id={file_id}"

        result = gdown.download(
            url,
            output_path,
            quiet=False
        )

        if result is None or not os.path.exists(output_path):
            raise RuntimeError(f"Download failed: {output_path}")


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    download_file(MODEL_ID, MODEL_PATH)

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


# --------------------------------------------------
# LOAD RATING HISTORY
# --------------------------------------------------

@st.cache_resource
def load_ratings():

    download_file(RATINGS_ID, RATINGS_PATH)

    data = np.load(RATINGS_PATH)

    return data["indptr"], data["indices"]


# --------------------------------------------------
# LOAD MOVIE DATASET
# --------------------------------------------------

@st.cache_data
def load_movies():

    return pd.read_csv("movie_titles.csv")


# --------------------------------------------------
# GENERATE RECOMMENDATIONS
# --------------------------------------------------

def recommend_movies(customer_id, model, indptr, indices, movies):

    customer_id = str(customer_id)

    user_mapping = model["user_mapping"]
    movie_mapping = model["movie_mapping"]

    if customer_id not in user_mapping:
        return None

    user_inner = user_mapping[customer_id]

    # Get movies already rated by this customer

    start = indptr[user_inner]
    end = indptr[user_inner + 1]

    rated_movies = set(indices[start:end])

    recommendations = []

    # Predict ratings for movies not already rated

    for movie_id, movie_inner in movie_mapping.items():

        if movie_inner in rated_movies:
            continue

        prediction = (
            model["global_mean"]
            + model["bu"][user_inner]
            + model["bi"][movie_inner]
            + np.dot(
                model["pu"][user_inner],
                model["qi"][movie_inner]
            )
        )

        prediction = np.clip(prediction, 1, 5)

        recommendations.append({
            "Movie_Id": str(movie_id),
            "Predicted Rating": round(float(prediction), 2)
        })

    recommendations_df = pd.DataFrame(recommendations)

    # Sort by predicted rating

    recommendations_df = recommendations_df.sort_values(
        by="Predicted Rating",
        ascending=False
    )

    # Add movie names and release years

    movies["Movie_Id"] = movies["Movie_Id"].astype(str)

    recommendations_df = recommendations_df.merge(
        movies,
        on="Movie_Id",
        how="left"
    )

    return recommendations_df.head(10)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

try:

    with st.spinner("Loading recommendation system..."):

        model = load_model()
        indptr, indices = load_ratings()
        movies = load_movies()

    st.success("Recommendation system is ready!")

    st.subheader("Find Your Recommended Movies")

    customer_id = st.text_input(
        "Enter your Customer ID",
        placeholder="Example: 712664"
    )

    if st.button("Get Recommendations"):

        if customer_id.strip() == "":
            st.warning("Please enter a Customer ID.")

        else:

            result = recommend_movies(
                customer_id.strip(),
                model,
                indptr,
                indices,
                movies
            )

            if result is None:

                st.error("Customer ID not found in the dataset.")

            elif result.empty:

                st.warning("No recommendations available.")

            else:

                st.subheader("🍿 Your Top 10 Movie Recommendations")

                st.dataframe(
                    result[
                        ["Movie_Id", "Name", "Year", "Predicted Rating"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

except Exception as e:

    st.error("Something went wrong while loading the application.")
    st.exception(e)
