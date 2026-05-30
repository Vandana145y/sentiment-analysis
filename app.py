import streamlit as st
import pickle
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    words = []

    for word in text.split():

        if word not in stop_words:
            words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(words)

st.title("Restaurant Review Sentiment Analysis")

review = st.text_area("Enter Review")

if st.button("Predict"):

    review = clean_text(review)

    vector = vectorizer.transform([review])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.success("Positive Review 😊")

    else:
        st.error("Negative Review 😞")