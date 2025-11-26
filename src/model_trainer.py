"""
Model Training Utilities
"""

from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_recall_curve
import numpy as np

class FraudModelTrainer:
    """Train fraud detection models with CV"""
    
    def __init__(self):
        self.models = []
        self.best_threshold = 0.5
    
    def train_with_cv(self, X, y, cat_indices, n_splits=5):
        """Train with cross-validation"""
        print(f"\n🔄 Training with {n_splits}-fold CV...")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_predictions = np.zeros(len(X))
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\n📁 Fold {fold + 1}/{n_splits}")
            
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Calculate class weights
            fraud_count = y_train.sum()
            normal_count = len(y_train) - fraud_count
            fraud_weight = normal_count / fraud_count
            
            model = CatBoostClassifier(
                iterations=1000,
                depth=8,
                learning_rate=0.05,
                loss_function='Logloss',
                eval_metric='AUC',
                class_weights={0: 1.0, 1: fraud_weight},
                random_seed=42,
                verbose=100,
                early_stopping_rounds=100,
                task_type='CPU'
            )
            
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                cat_features=cat_indices,
                use_best_model=True
            )
            
            oof_predictions[val_idx] = model.predict_proba(X_val)[:, 1]
            self.models.append(model)
            
            fold_auc = roc_auc_score(y_val, oof_predictions[val_idx])
            print(f"✅ Fold {fold + 1} AUC: {fold_auc:.4f}")
        
        cv_auc = roc_auc_score(y, oof_predictions)
        print(f"\n🎯 Overall CV AUC: {cv_auc:.4f}")
        
        return oof_predictions
    
    def optimize_threshold(self, y_true, y_pred_proba):
        """Find optimal threshold"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        best_idx = np.argmax(f1_scores)
        self.best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        
        print(f"\n🎚️ Best threshold: {self.best_threshold:.3f}")
        
        return self.best_threshold
    
    def predict(self, X):
        """Predict using ensemble"""
        predictions = np.zeros(len(X))
        
        for model in self.models:
            predictions += model.predict_proba(X)[:, 1]
        
        predictions /= len(self.models)
        
        return (predictions > self.best_threshold).astype(int), predictions