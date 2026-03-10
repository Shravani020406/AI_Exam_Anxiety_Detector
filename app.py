import streamlit as st
import requests

st.title("AI Based Exam Anxiety Detector")

st.write("Enter your thoughts about upcoming exams")

text = st.text_area("How do you feel about exams?")

if st.button("Analyze Anxiety"):

    if text != "":

        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"text": text}
        )

        result = response.json()

        st.success(
            "Predicted Anxiety Level: "
            + result["anxiety_level"]
        )

    else:
        st.warning("Please enter some text")