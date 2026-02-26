import pandas as pd
import os
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

from src.preprocess import preprocess_data


def train_model():

    os.makedirs("models", exist_ok=True)
    os.makedirs("images", exist_ok=True)

    df = pd.read_csv("data/loan_approval_data.csv")
    df = preprocess_data(df)

    df["Loan_Approved"] = df["Loan_Approved"].map({
        "Yes":1,
        "No":0,
        1:1,
        0:0
    })
    df = df.dropna(subset=["Loan_Approved"])
    df["Loan_Approved"] = df["Loan_Approved"].astype(int)

    # Split X and y
    X = df.drop("Loan_Approved", axis=1)
    y = df["Loan_Approved"]

    # OneHotEncode categorical
    cat_cols = X.select_dtypes(include=["object"]).columns
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(X[cat_cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=X.index
    )

    X = pd.concat([X.drop(columns=cat_cols), encoded_df], axis=1)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model (Stronger than NB → RandomForest)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoder, "models/encoder.pkl")

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.savefig("images/confusion_matrix.png")
    plt.close()

    print("Training Completed & Model Saved ✅")


if __name__ == "__main__":
    train_model()