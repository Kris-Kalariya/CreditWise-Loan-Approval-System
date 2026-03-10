# 💳 CreditWise – Intelligent Loan Approval System

## 🚀 Overview

CreditWise is a Machine Learning-powered loan approval system designed for SecureTrust Bank to automate and optimize the loan verification process.

Traditionally, loan approvals were handled manually by officers reviewing income proofs, employment status, credit history, and financial records. This process was:

- Time-consuming
- Inconsistent
- Prone to human bias
- Financially risky

This project introduces a **Supervised Machine Learning Classification Model** that predicts whether a loan application should be:

- ✅ Approved
- ❌ Rejected

before final human verification.

---

## 🎯 Problem Statement

SecureTrust Bank faces two major challenges:

1. Good customers sometimes get rejected (loss of business).
2. High-risk customers sometimes get approved (financial loss).

The objective is to build an intelligent system that:

- Learns from historical loan data
- Identifies hidden approval patterns
- Provides fast, unbiased decisions
- Improves risk management

---

## 🧠 Solution Approach

### 1️⃣ Data Preprocessing
- Missing value imputation (Mean & Most Frequent)
- Categorical encoding (OneHotEncoder)
- Target validation
- Feature scaling (StandardScaler)

### 2️⃣ Exploratory Data Analysis (EDA)
- Class distribution analysis
- Income distribution
- Credit score impact
- Correlation heatmap
- Outlier detection

### 3️⃣ Model Training
Multiple supervised models were evaluated:

- Logistic Regression
- K-Nearest Neighbors
- Naive Bayes
- ✅ Random Forest (Selected Best Model)

### 4️⃣ Model Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### 5️⃣ Deployment
- Model persistence using Joblib
- Streamlit interactive web dashboard
- CSV upload for batch prediction

---

## 📂 Project Structure

```
CreditWise-Loan-Approval-System/
│
├── data/
│ └── loan_approval_data.csv
│
├── images/
│ ├── confusion_matrix.png
│ └── correlation_heatmap.png
│
├── models/
│ ├── best_model.pkl
│ ├── scaler.pkl
│ └── encoder.pkl
│
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── predict.py
│ └── init.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 📊 Key Visualizations

### 🔍 Class Distribution
- Shows approval vs rejection balance

### 📈 Correlation Heatmap
- Identifies relationships between financial indicators and approval decision

### 🧠 Confusion Matrix
- Displays model prediction performance

---

## 📈 Model Performance

The Random Forest model demonstrated:

- High classification accuracy
- Strong precision-recall balance
- Robust performance across financial features

Evaluation Metrics Used:

- Accuracy Score
- Precision
- Recall
- F1 Score

---

## 🏦 Business Impact

The CreditWise system enables SecureTrust Bank to:

- Reduce manual workload
- Minimize approval bias
- Improve risk detection
- Reduce bad loan approvals
- Increase operational efficiency

It supports data-driven lending decisions.

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## ▶️ How To Run Locally

### 1️⃣ Install Dependencies

---

## 📊 Key Visualizations

### 🔍 Class Distribution
- Shows approval vs rejection balance

### 📈 Correlation Heatmap
- Identifies relationships between financial indicators and approval decision

### 🧠 Confusion Matrix
- Displays model prediction performance

---

## 📈 Model Performance

The Random Forest model demonstrated:

- High classification accuracy
- Strong precision-recall balance
- Robust performance across financial features

Evaluation Metrics Used:

- Accuracy Score
- Precision
- Recall
- F1 Score

---

## 🏦 Business Impact

The CreditWise system enables SecureTrust Bank to:

- Reduce manual workload
- Minimize approval bias
- Improve risk detection
- Reduce bad loan approvals
- Increase operational efficiency

It supports data-driven lending decisions.

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## ▶️ How To Run Locally

### 1️⃣ Install Dependencies
pip install -r requirements.txt

### 2️⃣ Train Model
python -m src.train

### 3️⃣ Run Streamlit App
streamlit run app.py

### 4️⃣ Upload CSV for Prediction

Upload loan applicant dataset and get instant approval predictions.

---

## 🔮 Future Improvements

- Add probability confidence score
- Add feature importance visualization
- Implement XGBoost / Gradient Boosting
- Add model comparison dashboard
- Deploy to cloud (Render / HuggingFace Spaces)
- Add REST API endpoint (FastAPI)

---

## 👨‍💻 Author

**Kris Kalariya**  
Machine Learning Engineer  
GitHub: https://github.com/Kris-Kalariya  

---

⭐ If you found this project helpful, consider giving it a star!
