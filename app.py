import streamlit as st
import joblib


# Load model
model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")
encoder = joblib.load("encoder.pkl")


st.title("🛒 Product Category Prediction")

st.write("Enter product description and predict category")


text = st.text_area(
    "Product Description"
)


if st.button("Predict"):

    if text:

        # transform text
        text_tfidf = tfidf.transform([text])

        # prediction
        prediction = model.predict(text_tfidf)

        # decode label
        category = encoder.inverse_transform(prediction)

        st.success(f"Category: {category[0]}")

    else:
        st.warning("Please enter product description")