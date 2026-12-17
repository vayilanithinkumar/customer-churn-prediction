# customer-churn-prediction
This is the churn prediction of the employees


📊 Customer Churn Prediction System (XGBoost + FastAPI + Streamlit + Docker)

An end-to-end machine learning web application that predicts customer churn probability in real time. Built with an XGBoost classifier, served via a FastAPI REST backend, and paired with an interactive Streamlit frontend—all packaged into a lightweight Docker container for one-command deployment.

🚀 Key Features

• Real-Time Churn Scoring: Predicts binary churn risk (Yes/No) alongside calibrated churn probability percentages.
• Decoupled API Architecture: FastAPI validates incoming customer payloads using Pydantic schemas and runs serialized preprocessing (StandardScaler) and inference (XGBClassifier).
• Interactive Web Interface: Clean Streamlit UI allowing business teams to test customer profiles and receive instant retention recommendations.
• Containerized Deployment: Fully reproducible python:3.10-slim Docker image ready for cloud hosting.

🛠️ Tech Stack

• Machine Learning: Python, Scikit-Learn, XGBoost, Pandas, NumPy, Joblib
• Backend API: FastAPI, Uvicorn, Pydantic
• Frontend UI: Streamlit, Requests
• DevOps / Deployment: Docker


