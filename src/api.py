from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
from src.model import FraudDetectionModel

app = FastAPI(title="Fraud Detection API", version="1.0")

# Загружаем модель при старте
model = FraudDetectionModel()
model.load_model()

class Transaction(BaseModel):
    cst_dim_id: str
    amount: float
    docno: int
    direction: str
    transdate_beh: str
    monthly_os_changes: Optional[float] = 0
    monthly_phone_model_changes: Optional[float] = 0
    last_phone_model_categorical: Optional[str] = "NA"
    last_os_categorical: Optional[str] = "NA"
    logins_last_7_days: Optional[float] = 0
    logins_last_30_days: Optional[float] = 0
    login_frequency_7d: Optional[float] = 0
    login_frequency_30d: Optional[float] = 0
    freq_change_7d_vs_mean: Optional[float] = 0
    logins_7d_over_30d_ratio: Optional[float] = 0
    avg_login_interval_30d: Optional[float] = 0
    std_login_interval_30d: Optional[float] = 0
    var_login_interval_30d: Optional[float] = 0
    ewm_login_interval_7d: Optional[float] = 0
    burstiness_login_interval: Optional[float] = 0
    fano_factor_login_interval: Optional[float] = 0
    zscore_avg_login_interval_7d: Optional[float] = 0
    hour: Optional[int] = 12
    dayofweek: Optional[int] = 0

class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    prediction: int

@app.get("/")
def root():
    return {"message": "Fraud Detection API", "status": "running"}

@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(transaction: Transaction):
    """Предсказание для одной транзакции"""
    try:
        df = pd.DataFrame([transaction.dict()])
        predictions, probas = model.predict(df)
        
        return PredictionResponse(
            is_fraud=bool(predictions[0] == 1),
            fraud_probability=float(probas[0]),
            prediction=int(predictions[0])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_batch")
def predict_batch(transactions: List[Transaction]):
    """Предсказание для батча транзакций"""
    try:
        df = pd.DataFrame([t.dict() for t in transactions])
        results = model.predict_with_explanation(df)
        return results.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model.model is not None}