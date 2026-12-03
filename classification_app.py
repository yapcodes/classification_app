# Part B: Streamlit app for diabetes prediction

import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(page_title="Diabetes Prediction App", page_icon="🩺")

# Load the saved model
model = joblib.load("classification_model.joblib")

# Title and instructions
st.title("🩺 Diabetes Risk Prediction App")
st.write(
    "This app uses a machine learning model trained on the Pima Indians "
    "Diabetes dataset. Enter the patient's information below and click "
    "**Predict** to see the result."
)
st.write("**How to use:** 1) Fill in the 8 values. 2) Click the Predict button. 3) Read the result.")

st.subheader("Patient Information")

# User inputs (two columns to keep the page tidy)
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies (number of times)", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose (mg/dL)", min_value=40, max_value=300, value=120, step=1)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=30, max_value=130, value=70, step=1)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=5, max_value=100, value=25, step=1)

with col2:
    insulin = st.number_input("Insulin (mu U/ml)", min_value=10, max_value=900, value=80, step=1)
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=30.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.05, max_value=2.50, value=0.40, step=0.01)
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=35, step=1)

# Put the inputs in a table with the SAME column names used in training
input_data = pd.DataFrame({
    "Pregnancies": [pregnancies],
    "Glucose": [glucose],
    "BloodPressure": [blood_pressure],
    "SkinThickness": [skin_thickness],
    "Insulin": [insulin],
    "BMI": [bmi],
    "DiabetesPedigreeFunction": [dpf],
    "Age": [age],
})

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"The model predicts: **Diabetes** (probability: {probability:.1%})")
    else:
        st.success(f"The model predicts: **No Diabetes** (probability of diabetes: {probability:.1%})")

    st.write("Values you entered:")
    st.dataframe(input_data)

st.caption(
    "Note: This app is for learning only. It is not medical advice. "
    "Please talk to a doctor for a real diagnosis."
)
