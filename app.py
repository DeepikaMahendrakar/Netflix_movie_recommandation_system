
import streamlit as st
import pandas as pd
import pickle
import os
import gdown

# Page configuration
st.set_page_config(
    page_title="Netflix Recommendations",
    page_icon="🎬",
    layout="wide"
)

# Netflix-inspired CSS
st.markdown("""
<style>
.stApp {
    background-color: #141414;
    color: white;
}

h1 {
    color: #E50914;
    text-align: center;
    font-size: 50px;
}

h2, h3, p, label {
    color: white !important;
}

.stButton > button {
    background-color: #E50914;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


MODEL_PATH = "final_svd.pkl"
FILE_ID = "1Nki_26Oujwm57Gx2H0Gx9WkfI8noo5uI"

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        url = f"https://drive.google.com/uc?id={FILE_ID}"

        gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


# Load movie dataset
@st.cache_data
def load_movies():
    return pd.read_csv("movie_titles.csv")


#final_svd = load_model()
try:
    with st.spinner("Loading recommendation model..."):
        final_svd = load_model()

    st.success("Recommendation model loaded successfully!")

except Exception as e:
    st.error("Model loading failed!")
    st.exception(e)
    st.stop()
movies = load_movies()


# Recommendation function
def recommend_movies(customer_id, top_n=10):

    trainset = final_svd.trainset

    # Check whether customer exists
    try:
        inner_uid = trainset.to_inner_uid(str(customer_id))
    except ValueError:
        return pd.DataFrame()

    # Find movies already rated by customer
    rated_movies = {
        trainset.to_raw_iid(inner_iid)
        for inner_iid, rating in trainset.ur[inner_uid]
    }

    predictions = []

    for movie_id in movies["Movie_Id"].unique():

        if str(movie_id) in rated_movies:
            continue

        predicted_rating = final_svd.predict(
            str(customer_id),
            str(movie_id)
        ).est

        predictions.append({
            "Movie_Id": movie_id,
            "Predicted_Rating": predicted_rating
        })

    recommendations = pd.DataFrame(predictions)

    recommendations = recommendations.sort_values(
        by="Predicted_Rating",
        ascending=False
    ).head(top_n)

    recommendations = recommendations.merge(
        movies,
        on="Movie_Id"
    )

    return recommendations[
        ["Name", "Year", "Predicted_Rating"]
    ]


# Application heading
st.markdown(
    "<h1>NETFLIX</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h3 style='text-align:center;'>"
    "Discover Your Next Favourite Movie 🍿"
    "</h3>",
    unsafe_allow_html=True
)

st.write("---")


# Customer ID input
customer_id = st.number_input(
    "Enter Customer ID",
    min_value=1,
    step=1,
    value=712664
)


# Recommendation button
if st.button("Get Recommendations"):

    with st.spinner("Finding your favourite movies..."):

        recommendations = recommend_movies(customer_id)

    if recommendations.empty:

        st.warning("Customer ID not found or no recommendations available.")

    else:

        st.subheader("Your Top 10 Recommendations")

        for index, row in recommendations.iterrows():

            st.markdown(
                f"""
                <div style="
                    background-color:#252525;
                    padding:18px;
                    margin:10px 0;
                    border-radius:10px;
                ">
                    <h3>{index + 1}. {row['Name']}</h3>
                    <p>Release Year: {row['Year']}</p>
                    <p>Predicted Rating: ⭐ {row['Predicted_Rating']:.2f}/5</p>
                </div>
                """,
                unsafe_allow_html=True
            )
