# 🎬 Netflix Movie Recommendation System

## Project Overview
Developed a personalized movie recommendation system using Collaborative Filtering and Singular Value Decomposition (SVD).

The system predicts customer ratings for movies and recommends the Top 10 movies based on predicted preferences.

## Problem Statement
Users often struggle to discover movies matching their interests. This project addresses that problem by using historical customer ratings to generate personalized recommendations.

## Dataset Information
- Total ratings: 17.3 million
- Unique customers: 143,458
- Unique movies: 1,350
- Rating scale: 1–5

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-Surprise
- Streamlit
- Pickle
- Google Colab

## Machine Learning Approach

**Algorithm:** Singular Value Decomposition (SVD)

SVD is a matrix factorization technique used in collaborative filtering recommendation systems.

The model learns latent features from customer-movie rating interactions and predicts ratings for movies a customer has not rated.

## Model Evaluation

Evaluation on a held-out test dataset:

- RMSE: 0.8481
- MAE: 0.6587

## Application Features
- Customer ID-based recommendations.
- Personalized Top 10 movie suggestions.
- Predicted movie ratings.
- Excludes movies already rated by the customer.
- Netflix-inspired Streamlit interface.

## How to Run the Project

1. Clone this repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Ensure the following files are available:
   - app.py
   - final_svd.pkl
   - movie_titles.csv

4. Run the application:

   `streamlit run app.py`

## Project Outcome

Successfully developed an end-to-end movie recommendation application that uses collaborative filtering to generate personalized movie suggestions through an interactive web interface.
