from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

# Initialize the API application
app = FastAPI(
    title="Motor Insurance Analytics API",
    description="RESTful API for predicting claim frequency using ML models.",
    version="1.0.0"
)

# --- 1. DEFINE YOUR EXPECTED INPUTS (Matches your Streamlit UI) ---
class PolicyInput(BaseModel):
    Driver_Age: int
    Vehicle_Age: int
    SumInsured: float
    NCD_Years: int
    Vehicle_Body_Type: str 
    Car_Make: str
    Gender: str

# --- 2. LOAD THE MODELS ON STARTUP ---
# Get the directory where api.py is currently located (the 'scripts' folder)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Point directly to the deployment sub-folder
MODEL_DIR = os.path.join(CURRENT_DIR, 'deployment')
models = {}

@app.on_event("startup")
def load_models():
    """Loads the trained model into memory when the server starts."""
    try:
        # Exact filename provided
        xgb_path = os.path.join(MODEL_DIR, 'pricing_best_xgb.joblib')
        
        if os.path.exists(xgb_path):
            models['xgboost'] = joblib.load(xgb_path)
            print("✅ XGBoost deployment model loaded successfully!")
        else:
            print(f"⚠️ Warning: Model not found at {xgb_path}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

# --- 3. CREATE THE ENDPOINTS ---
@app.get("/")
def health_check():
    """Public health check endpoint to verify deployment status."""
    return {
        "status": "Online", 
        "data_source": "Synthetic (Safe for Public Review)",
        "model_loaded": 'xgboost' in models
    }

@app.post("/predict")
def predict_frequency(policy: PolicyInput):
    """Generates a claim frequency prediction from policy data."""
    if 'xgboost' not in models:
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")
    
    try:
        xgb_model = models['xgboost']
        expected_cols = xgb_model.feature_names_in_
        
        # 1. Initialize a dictionary with all expected columns set to 0
        input_dict = {col: 0 for col in expected_cols}
        
        # 2. Map direct numeric inputs
        # (Make sure these names match your exact X_train column names)
        if 'Driver_Age' in input_dict: input_dict['Driver_Age'] = policy.Driver_Age
        if 'Vehicle_Age' in input_dict: input_dict['Vehicle_Age'] = policy.Vehicle_Age
        if 'SumInsured' in input_dict: input_dict['SumInsured'] = policy.SumInsured
        if 'NCD_Years' in input_dict: input_dict['NCD_Years'] = policy.NCD_Years
        
        # 3. Smart One-Hot Encoding for Categorical variables
        # This translates "Male" into Gender_Male = 1
        categorical_mappings = [
            ('Vehicle_Body_Type', policy.Vehicle_Body_Type),
            ('Car_Make', policy.Car_Make),
            ('Gender', policy.Gender)
        ]
        
        for prefix, value in categorical_mappings:
            # Assumes pandas get_dummies format: Prefix_Value (e.g., Gender_Male)
            encoded_col_name = f"{prefix}_{value}"
            if encoded_col_name in input_dict:
                input_dict[encoded_col_name] = 1
                
        # 4. Convert to DataFrame and predict
        input_df = pd.DataFrame([input_dict])
        
        # Ensure exact column order
        input_df = input_df[expected_cols]
        prediction = float(xgb_model.predict(input_df)[0])
        
        # Determine risk tier based on frequency prediction
        risk_tier = "High Risk" if prediction > 0.5 else "Standard Risk"
        
        return {
            "status": "success",
            "predicted_claim_frequency": round(prediction, 4),
            "risk_tier": risk_tier,
            "processed_features": list(input_df.columns[input_df.iloc[0] > 0]) # Shows which dummy variables fired
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")