from fastapi import FastAPI
from pydantic import BaseModel
from xgboost import XGBClassifier
import numpy as np

# 1. Create the app
app = FastAPI(title="Fraud Detection API")

# 2. Load the trained model
model = XGBClassifier()
model.load_model("models/fraud_model.json")

# 3. Define what a transaction looks like (the 30 features)
class Transaction(BaseModel):
    features: list[float]    # a list of 30 numbers (Time, V1-V28, Amount)

# 4. The prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):
    # convert the features into the shape the model expects
    x = np.array(transaction.features).reshape(1, -1)
    
    # get the fraud probability
    fraud_probability = float(model.predict_proba(x)[0][1])
    
    # decide fraud or not (threshold 0.5)
    is_fraud = fraud_probability >= 0.5
    
    return {
        "fraud_probability": fraud_probability,
        "is_fraud": is_fraud
    }

# 5. A simple health check
@app.get("/")
def home():
    return {"message": "Fraud Detection API is running"}