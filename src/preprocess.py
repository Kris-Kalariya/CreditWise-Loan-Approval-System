import pandas as pd
from sklearn.impute import SimpleImputer

def preprocess_data(df):

    # Drop Applicant ID
    if "Applicant_ID" in df.columns:
        df = df.drop("Applicant_ID", axis=1)

    # Separate types
    categorical_cols = df.select_dtypes(include=["object"]).columns
    numerical_cols = df.select_dtypes(include=["float64","int64"]).columns

    # Handle Missing Values
    num_imp = SimpleImputer(strategy="mean")
    df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

    cat_imp = SimpleImputer(strategy="most_frequent")
    df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

    return df