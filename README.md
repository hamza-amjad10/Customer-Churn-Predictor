Customer Churn Prediction Web App

A Machine Learning Web App built with Streamlit and Logistic Regression to predict whether a telecom customer is likely to churn (leave the service) or stay.

Features

Interactive Streamlit web app.

Accepts customer details like gender, tenure, internet service, contract type, etc.

Data preprocessing pipeline:

Standard Scaling (MonthlyCharges, TotalCharges, Tenure)

Label Encoding (binary categorical features)

One-Hot Encoding (multi-category features)

Uses a Logistic Regression model trained with class_weight='balanced'.

Real-time prediction of Churn (Yes/No).

Tech Stack:

Python 3

Pandas, NumPy (data handling)

Scikit-learn (preprocessing + Logistic Regression)

Joblib (model persistence,load,save)

Streamlit (frontend web app)

📂 Project Structure
```
├── 7 churn.csv                 # Dataset
├── logistic_regression_model.py              # Training script (preprocessing + model training + save pkl files)
├── web_app.py                      # Streamlit web app
├── logistic_model_churn.pkl    # Saved ML model
├── scaler_churn.pkl            # Scaler object
├── lablel_encoder_churn.pkl    # Label Encoder
├── ohe_churn.pkl               # OneHotEncoder
├── target_le_churn.pkl         # Target LabelEncoder
└── README.md                   # Project documentation
```
Installation

Clone the repo:

git clone https://github.com/hamza-amjad10/Customer-Churn-Predictor.git
cd churn-prediction-app


Create a virtual environment & install requirements:

pip install -r requirements.txt


Run the app:

streamlit run app.py

Dataset

The dataset is a telecom customer churn dataset with the following features:

Demographics: Gender, Senior Citizen, Partner, Dependents

Services: Phone Service, Multiple Lines, Internet, Online Security, Tech Support, Streaming Services

Account Info: Contract, Paperless Billing, Payment Method, Monthly Charges, Total Charges, Tenure

Target Variable: Churn (Yes/No)

Model Performance

After training Logistic Regression:

Accuracy: ~80–82%

Balanced with class_weight='balanced' to handle class imbalance.

Outputs classification report & confusion matrix for evaluation.

🌐 Deployment

This Streamlit app can be deployed easily on:

Streamlit Cloud (free, 1-click deploy)


Dataset inspired by Telco Customer Churn Dataset.

Built with ❤️ using Python, Scikit-learn, and Streamlit.
