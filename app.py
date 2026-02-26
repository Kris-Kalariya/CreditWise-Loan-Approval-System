import streamlit as st
import pandas as pd
from src.train import train_model
from src.predict import predict_loan

st.set_page_config(layout="wide")
st.title("💳 CreditWise Loan Approval System")

menu = st.sidebar.selectbox("Navigation", ["Train Model","Upload & Predict"])

if menu == "Train Model":

    if st.button("Start Training"):
        train_model()
        st.success("Model Trained Successfully!")

elif menu == "Upload & Predict":

    file = st.file_uploader("Upload Loan Applicant CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.write("Preview:", df.head())

        if st.button("Predict Loan Approval"):
            result = predict_loan(df)
            df["Loan_Approval_Prediction"] = result
            st.write(df.head())
            st.success("Prediction Completed!")