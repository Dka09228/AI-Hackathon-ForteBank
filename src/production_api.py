"""
Production FastAPI for Fraud Detection
Run: python scripts/deploy_api.py
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection for mobile banking transactions",
    version="1.0.0"
)

# Load model at startup
MODEL_PATH = Path("models/fraud_model_cv.pkl")
METADATA_PATH = Path("models/model_metadata.json")

try:
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    logger.info("✅ Model loaded successfully")
except Exception as e:
    logger.error(f"❌ Error loading model: {e}")
    model = None
    metadata = {}

# Request/Response models
class TransactionInput(BaseModel):
    cst_dim_id: str
    amount: float = Field(..., gt=0)
    hour: int = Field(..., ge=0, le=23)
    direction: Optional[str] = None
    # Add other features as needed

class PredictionOutput(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_score: float
    risk_level: str
    timestamp: str
    model_version: str

@app.get("/")
def root():
    """API information"""
    return {
        "service": "Fraud Detection API",
        "version": "1.0.0",
        "status": "active" if model else "model not loaded",
        "endpoints": {
            "predict": "/predict",
            "batch": "/predict/batch",
            "health": "/health",
            "metrics": "/metrics"
        }
    }

@app.get("/health")
def health_check():
    """Health check"""
    return {
        "status": "healthy" if model else "unhealthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/metrics")
def get_metrics():
    """Get model metrics"""
    if not metadata:
        raise HTTPException(status_code=503, detail="Model metadata not available")
    
    return {
        "training_date": metadata.get('training_date'),
        "cv_auc": metadata.get('cv_auc'),
        "best_threshold": metadata.get('best_threshold'),
        "n_features": metadata.get('n_features'),
        "n_samples": metadata.get('n_samples')
    }

@app.post("/predict", response_model=PredictionOutput)
def predict_transaction(transaction: TransactionInput):
    """Predict single transaction"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        data = pd.DataFrame([transaction.dict()])
        
        # Make prediction
        y_pred, y_pred_proba = model.predict(data)
        
        # Classify risk level
        prob = float(y_pred_proba[0])
        if prob > 0.8:
            risk_level = "CRITICAL"
        elif prob > 0.6:
            risk_level = "HIGH"
        elif prob > 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return PredictionOutput(
            transaction_id=transaction.cst_dim_id,
            is_fraud=bool(y_pred[0]),
            fraud_probability=prob,
            risk_score=prob,
            risk_level=risk_level,
            timestamp=datetime.now().isoformat(),
            model_version="1.0.0"
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)