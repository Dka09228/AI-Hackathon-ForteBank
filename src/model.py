import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pathlib import Path

class FraudDetectionModel:
    """Модель для детекции мошенничества"""
    
    def __init__(self, model_path='src/fraud_model.cbm', feature_info_path='src/feature_info.json'):
        self.model_path = model_path
        self.feature_info_path = feature_info_path
        self.model = None
        self.feature_names = None
        self.cat_indices = None
        
    def load_model(self):
        """Загрузка обученной модели"""
        self.model = CatBoostClassifier()
        self.model.load_model(self.model_path)
        
        with open(self.feature_info_path, 'r', encoding='utf-8') as f:
            feature_info = json.load(f)
            self.feature_names = feature_info['feature_names']
            self.cat_indices = feature_info['cat_indices']
        
        print(f"✅ Модель загружена: {self.model_path}")
        return self
    
    def prepare_features(self, df):
        """Подготовка признаков для предсказания"""
        # Убедимся что все нужные колонки есть
        missing_cols = set(self.feature_names) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Отсутствуют колонки: {missing_cols}")
        
        # Выбираем только нужные колонки в правильном порядке
        X = df[self.feature_names].copy()
        
        # Заполняем пропуски в категориальных
        cat_cols = [self.feature_names[i] for i in self.cat_indices]
        for col in cat_cols:
            X[col] = X[col].fillna("NA").astype(str)
        
        return X
    
    def predict(self, df, threshold=0.5):
        """Предсказание мошенничества"""
        if self.model is None:
            self.load_model()
        
        X = self.prepare_features(df)
        probas = self.model.predict_proba(X)[:, 1]
        predictions = (probas > threshold).astype(int)
        
        return predictions, probas
    
    def predict_with_explanation(self, df, top_n=5):
        """Предсказание с объяснением (feature importance)"""
        predictions, probas = self.predict(df)
        
        results = []
        for idx, (pred, proba) in enumerate(zip(predictions, probas)):
            result = {
                'index': idx,
                'prediction': int(pred),
                'fraud_probability': float(proba),
                'is_fraud': bool(pred == 1)
            }
            results.append(result)
        
        return pd.DataFrame(results)