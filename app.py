# Gender -> 1 Female, 0 Male
# Churn -> 1 Yes, 0 No
# scaler is exported as scaler.pkl
# Model is exported as xgb_model.pkl
# Order of the X -> ['Age', 'Gender', 'Tenure', 'MonthlyCharges']

 
import os
import threading
import time
from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel
import requests
import streamlit as st
import uvicorn


# 1. STREAMLIT PAGE CONFIG (Must be the very first st. command)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered",
)



# 2. LOAD SAVED MODEL & SCALER

@st.cache_resource
def load_artifacts():
  model = joblib.load("xg_model.pkl")
  scaler = joblib.load("scaler.pkl")
  return model, scaler

model, scaler = load_artifacts()


# 3. FASTAPI BACKEND SETUP

api = FastAPI(title="Customer Churn Prediction API")

class CustomerInput(BaseModel):
  Age: int
  Gender: str
  Tenure: int
  MonthlyCharges: float

@api.post("/predict")
def predict_churn(customer: CustomerInput):
  df = pd.DataFrame([customer.model_dump()])
  df["Gender"] = df["Gender"].apply(lambda x: 1 if x == "Female" else 0)

  if hasattr(scaler, "feature_names_in_"):
    df = df[list(scaler.feature_names_in_)]
  else:
    df = df[["Age", "Gender", "Tenure", "MonthlyCharges"]]

  scaled_data = scaler.transform(df)
  prediction = int(model.predict(scaled_data)[0])
  probability = float(model.predict_proba(scaled_data)[0][1])

  return {
      "churn_prediction": prediction,
      "churn_probability": round(probability, 4),
  }

def run_fastapi():
  uvicorn.run(api, host="127.0.0.1", port=8000, log_level="error")

@st.cache_resource
def start_backend():
  thread = threading.Thread(target=run_fastapi, daemon=True)
  thread.start()
  time.sleep(1.5)

start_backend()


# 4. STREAMLIT FRONTEND UI

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("📊 Customer Churn Prediction")
st.markdown(
    "Enter customer details below to predict the likelihood of churn using the"
    " FastAPI ML model."
)
st.divider()

with st.form("churn_form"):
  col1, col2 = st.columns(2)

  with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=49)
    gender = st.selectbox("Gender", ["Male", "Female"], index=0)

  with col2:
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=4)
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=500.0,
        value=88.35,
        step=5.0,
    )

  submitted = st.form_submit_button(
      "Predict Churn Risk", use_container_width=True
  )

if submitted:
  payload = {
      "Age": age,
      "Gender": gender,
      "Tenure": tenure,
      "MonthlyCharges": monthly_charges,
  }

  with st.spinner("Analyzing customer profile..."):
    try:
      response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
      response.raise_for_status()
      result = response.json()

      prob_percent = result["churn_probability"] * 100
      is_churn = result["churn_prediction"] == 1

      st.divider()
      st.subheader("Prediction Result")

      res_col1, res_col2 = st.columns(2)
      res_col1.metric(
          "Churn Prediction", "Yes (High Risk)" if is_churn else "No (Retained)"
      )
      res_col2.metric("Churn Probability", f"{prob_percent:.1f}%")

      st.progress(min(max(result["churn_probability"], 0.0), 1.0))

      if is_churn:
        st.error(
            " **Action Recommended:** High risk of churn. Consider offering a"
            " retention discount."
        )
      else:
        st.success(" **Low Risk:** Customer is likely to stay.")

    except requests.exceptions.ConnectionError:
      st.error(
          f" Cannot connect to the FastAPI backend at `{API_URL}`. Make sure"
          " no other app is blocking port 8000."
      )
    except Exception as e:
      st.error(f" Prediction error: {e}")





































































# import requests
# import streamlit as st

# st.title("Customer Churn Prediction")

# # 1. Collect inputs matching FastAPI's CustomerData schema
# gender = st.selectbox("Gender", ["Female", "Male"])
# age = st.number_input("Age", min_value=18, max_value=100, value=35)
# tenure = st.slider("Tenure (Years)", 0, 10, 3)
# monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=50000.0)
# contract_type = st.selectbox("How many years contract for", [1, 2, 3, 4])
# has_cr_card = st.selectbox("Has Credit Card?", [1, 0])
# is_active = st.selectbox("Is Active Member?", [1, 0])
# salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)

# # 2. Send data to FastAPI when button is clicked
# if st.button("Predict Churn"):
#   payload = {
#       "Gender": gender,
#       "Age": age,
#       "Tenure": tenure,
#       "MonthlyCharges": monthly_charges,
#       "ContractType": contract_types,
#       "InternetService": internet_service,
#       "TotalCharges": total_charges,
#       "TechSupport": tech_support,
#   }

#   try:
#     # Local URL (we will change '127.0.0.1' to the service name in Docker Compose)
#     response = requests.post("http://127.0.0", json=payload)
#     response.raise_for_status()
#     result = response.json()

#     # 3. Display prediction
#     prob = result["churn_probability"] * 100
#     if result["churn_prediction"] == 1:
#       st.error(f"High Churn Risk ({prob:.1f}% probability)")
#     else:
#       st.success(f"Low Churn Risk ({prob:.1f}% probability)")

#   except requests.exceptions.RequestException as e:
#     st.error(f"Could not connect to FastAPI backend: {e}")

















# import streamlit as st
# import joblib
# import pandas as pd
# # import numpy as np


# scaler = joblib.load('scaler.pkl')
# model = joblib.load('xg_model.pkl')


# st.title('Churn Prediction App')

# st.divider()

# st.write('Please enter the values and hit the predict button for getting a prediction.')

# st.divider()

# age = st.number_input("Enter age", min_value=10, max_value=100, value=30)

# tenure = st.number_input('Enter Tenure', min_value=0, max_value=130, value=10)

# monthlycharge = st.number_input("Enter Monthly Charge", min_value=30, max_value=150)

# gender = st.selectbox("Enter the Gender", ['Male', 'Female'])


# st.divider()


# predictbutton = st.button('predict!')

# if predictbutton:
#     gender_selected = 1 if gender == 'Female' else 0

#     X =  pd.DataFrame([[age, gender_selected, tenure, monthlycharge]], columns=['Age', 'Gender', 'Tenure', 'MonthlyCharges'])

#     # X1 = np.array(X)

#     X_array = scaler.transform(X)

#     prediction = model.predict(X_array)[0]

#     predicted = "Yes" if prediction == 1 else "No"

#     st.write(f"Predicted: {predicted}")
#     st.balloons()

# else:
#     st.write('Please enter the values and use predict button')