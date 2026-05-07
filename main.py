
# Step 1: Import necessary libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# Step 2: Load the IMDB dataset word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Step 3: Load the pre trained model with relu activation function
model = load_model('simplernn_imdb.h5')

# Helper Functions
# Function to decode reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

# Function to preprocess input text
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]  # 2 is for unknown words, +3 to offset reserved indices
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

# Prediction Function
def predict_sentiment(review):
    processed_input = preprocess_text(review)
    prediction = model.predict(processed_input)
    sentiment = 'Positive' if prediction[0][0] >= 0.5 else 'Negative'
    return sentiment, prediction[0][0]

# Streamlit application
import streamlit as st
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review to predict its sentiment (positive or negative).")

# User input
user_input= st.text_area("Movie Review")

if st.button('Classify'):

    preprocessed_input= preprocess_text(user_input)

    ## Make Preddiction
    prediction= model.predict(preprocessed_input)
    sentiment= 'Positive' if prediction[0][0] >= 0.5 else 'Negative'

    # Display the result
    st.write(f"Sentiment: {sentiment}")
    st.write(f"Prediction Score: {prediction[0][0]:.4f}")
else:
    st.write('Please enter a movie review.')

