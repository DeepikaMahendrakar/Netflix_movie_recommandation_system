
# Netflix Movie Recommendation System 🎬

## Project Overview
An end-to-end movie recommendation system built using Collaborative Filtering and Singular Value Decomposition (SVD).

The application recommends the Top 10 movies based on customer rating history.

## Dataset
- 17.3 million ratings
- 143,458 unique customers
- 1,350 unique movies
- Rating scale: 1 to 5

## Technologies
- Python
- Pandas
- NumPy
- Scikit-Surprise
- Streamlit

## Machine Learning Algorithm
Singular Value Decomposition (SVD)

## Model Evaluation
- RMSE: 0.8481
- MAE: 0.6587

## Features
- Customer ID-based recommendations
- Top 10 personalized movie suggestions
- Predicted ratings
- Excludes previously rated movies
- Interactive Streamlit application

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run application:

streamlit run app.py

## Model Storage
The trained SVD model is stored in Google Drive and downloaded automatically when the application starts.
