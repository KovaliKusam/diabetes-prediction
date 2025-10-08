import streamlit as st
import pandas as pd
import joblib
import numpy as np

dt_model = joblib.load("decision_tree_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Early Stage Diabetes Risk Prediction")
st.markdown("Predict the likelihood of diabetes based on patient symptoms and characteristics.")

def user_input_features():
    Age = st.number_input("Age", min_value=1, max_value=120, value=25)
    Gender = st.selectbox("Gender", ("Female", "Male"))
    Polyuria = st.selectbox("Polyuria (Excessive urination)?", ("No", "Yes"))
    Polydipsia = st.selectbox("Polydipsia (Excessive thirst)?", ("No", "Yes"))
    sudden_weight_loss = st.selectbox("Sudden Weight Loss?", ("No", "Yes"))
    weakness = st.selectbox("Weakness?", ("No", "Yes"))
    Polyphagia = st.selectbox("Polyphagia (Excessive hunger)?", ("No", "Yes"))
    Genital_thrush = st.selectbox("Genital Thrush?", ("No", "Yes"))
    visual_blurring = st.selectbox("Visual Blurring?", ("No", "Yes"))
    Itching = st.selectbox("Itching?", ("No", "Yes"))
    Irritability = st.selectbox("Irritability?", ("No", "Yes"))
    delayed_healing = st.selectbox("Delayed Healing?", ("No", "Yes"))
    partial_paresis = st.selectbox("Partial Paresis?", ("No", "Yes"))
    muscle_stiffness = st.selectbox("Muscle Stiffness?", ("No", "Yes"))
    Alopecia = st.selectbox("Alopecia?", ("No", "Yes"))
    Obesity = st.selectbox("Obesity?", ("No", "Yes"))

    mapping = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

    features = pd.DataFrame({
        "Age": [Age],
        "Gender": [mapping[Gender]],
        "Polyuria": [mapping[Polyuria]],
        "Polydipsia": [mapping[Polydipsia]],
        "sudden weight loss": [mapping[sudden_weight_loss]],
        "weakness": [mapping[weakness]],
        "Polyphagia": [mapping[Polyphagia]],
        "Genital thrush": [mapping[Genital_thrush]],
        "visual blurring": [mapping[visual_blurring]],
        "Itching": [mapping[Itching]],
        "Irritability": [mapping[Irritability]],
        "delayed healing": [mapping[delayed_healing]],
        "partial paresis": [mapping[partial_paresis]],
        "muscle stiffness": [mapping[muscle_stiffness]],
        "Alopecia": [mapping[Alopecia]],
        "Obesity": [mapping[Obesity]]
    })
    return features

input_df = user_input_features()

input_scaled = scaler.transform(input_df)

prediction = dt_model.predict(input_scaled)[0]
prediction_prob = dt_model.predict_proba(input_scaled)[0]

st.subheader("Prediction")
diabetes_label = {0: "No Diabetes", 1: "Diabetes"}
st.write(diabetes_label[prediction])

st.subheader("Prediction Probability")
st.bar_chart(pd.DataFrame({
    "No Diabetes": [prediction_prob[0]],
    "Diabetes": [prediction_prob[1]]
}))
