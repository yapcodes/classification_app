# Diabetes Prediction App

## Project Description
This project is a machine learning web app that predicts whether a patient
may have diabetes. It was built for BDA700: Health Analytics (Milestone 2).

## Dataset
Pima Indians Diabetes dataset (768 patients, 8 input features).
Target: `Outcome` (1 = diabetes, 0 = no diabetes).

## Model
- Logistic Regression inside a scikit-learn Pipeline
- Steps: fill missing values (median) -> scale features -> classify
- Data split: 80% training, 20% testing
- Saved as `classification_model.joblib`

## Files
- `classification_app.py` : the Streamlit app
- `classification_model.joblib` : the trained model
- `requirements.txt` : packages needed to run the app
- `README.md` : this file

## How to Run Locally
```
pip install -r requirements.txt
streamlit run classification_app.py
```

## Live App
https://group17classification.streamlit.app/

## Team Members (Group 15)
- Jannatul Ferdous Mim
- Nehrin Zaman

## Disclaimer
This app is for learning only and is not medical advice.
