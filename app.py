import streamlit as st
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

st.title("🎬 IMDb Movie Review Sentiment Classifier")

review = st.text_area("Enter your movie review:")

if st.button("Predict"):
    result = classifier(review)
    st.write(f"**Sentiment:** {result[0]['label']}")
    st.write(f"**Confidence:** {result[0]['score']:.2f}")
