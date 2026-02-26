import joblib
import pandas as pd
from src.preprocess import preprocess_data

def predict_loan(df):

    # Remove target if present
    if "Loan_Approved" in df.columns:
        df = df.drop("Loan_Approved", axis=1)

    # Preprocess
    df = preprocess_data(df)

    # Load saved models
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    encoder = joblib.load("models/encoder.pkl")

    # Identify categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    # Encode
    encoded = encoder.transform(df[cat_cols])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=df.index
    )

    df = pd.concat([df.drop(columns=cat_cols), encoded_df], axis=1)

    # Scale
    scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(scaled)

    return prediction