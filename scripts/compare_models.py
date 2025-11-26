import pandas as pd
import numpy as np
import joblib
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, classification_report
from pathlib import Path

def load_model(model_path):
    """Load any model"""
    if model_path.endswith('.cbm'):
        model = CatBoostClassifier()
        model.load_model(model_path)
        return model, 'catboost'
    else:
        model = joblib.load(model_path)
        return model, 'ensemble'

def prepare_features(df):
    """Prepare features"""
    exclude_cols = ['target', 'transdate', 'transdatetime', 'transdate_dt', 'transdatetime_dt']
    X = df[[c for c in df.columns if c not in exclude_cols]].copy()
    y = df['target'].copy()
    
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = X[col].fillna("MISSING").astype(str)
    
    numeric_cols = X.select_dtypes(include=['number']).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
    
    return X, y

def evaluate_model(model, model_type, X, y, name):
    """Evaluate a single model"""
    print(f"\n{'='*60}")
    print(f"📊 Evaluating: {name}")
    print(f"{'='*60}")
    
    if model_type == 'catboost':
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
    else:
        y_pred, y_pred_proba = model.predict(X)
    
    # Metrics
    auc = roc_auc_score(y, y_pred_proba)
    
    print(f"\n🎯 ROC-AUC: {auc:.4f}")
    print("\n" + classification_report(y, y_pred, target_names=['Normal', 'Fraud']))
    
    # Fraud detection
    total_fraud = y.sum()
    caught_fraud = ((y == 1) & (y_pred == 1)).sum()
    detection_rate = caught_fraud / total_fraud * 100
    
    print(f"✅ Fraud Detection: {caught_fraud:,}/{total_fraud:,} ({detection_rate:.1f}%)")
    
    # False alarms
    total_normal = len(y) - total_fraud
    false_alarms = ((y == 0) & (y_pred == 1)).sum()
    false_alarm_rate = false_alarms / total_normal * 100
    
    print(f"⚠️  False Alarms: {false_alarms:,}/{total_normal:,} ({false_alarm_rate:.1f}%)")
    
    return {
        'auc': auc,
        'detection_rate': detection_rate,
        'false_alarm_rate': false_alarm_rate,
        'caught_fraud': caught_fraud,
        'false_alarms': false_alarms
    }

def main():
    """Compare models"""
    print("="*80)
    print("🆚 MODEL COMPARISON")
    print("="*80)
    
    # Load data
    print("\n📂 Loading data...")
    df = pd.read_csv("data/processed/merged_clean.csv")
    X, y = prepare_features(df)
    
    # Models to compare
    models = []
    
    # Your model
    if Path('models/fraud_model_cv.pkl').exists():
        models.append(('models/fraud_model_cv.pkl', 'Your CV Ensemble'))
    
    # Teammate's model
    if Path('AI-Hackathon-ForteBank/src/fraud_model.cbm').exists():
        models.append(('AI-Hackathon-ForteBank/src/fraud_model.cbm', "Teammate's Model"))
    
    if len(models) == 0:
        print("❌ No models found!")
        return
    
    # Evaluate each model
    results = {}
    
    for model_path, model_name in models:
        model, model_type = load_model(model_path)
        results[model_name] = evaluate_model(model, model_type, X, y, model_name)
    
    # Comparison summary
    print("\n" + "="*80)
    print("🏆 COMPARISON SUMMARY")
    print("="*80)
    
    print(f"\n{'Metric':<25} | ", end='')
    for name in results.keys():
        print(f"{name:<25} | ", end='')
    print()
    print("-" * (27 + 28 * len(results)))
    
    metrics = ['auc', 'detection_rate', 'false_alarm_rate', 'caught_fraud', 'false_alarms']
    metric_names = ['ROC-AUC', 'Detection Rate %', 'False Alarm Rate %', 'Caught Fraud', 'False Alarms']
    
    for metric, metric_name in zip(metrics, metric_names):
        print(f"{metric_name:<25} | ", end='')
        values = [results[name][metric] for name in results.keys()]
        
        for val in values:
            if metric in ['auc']:
                print(f"{val:>24.4f} | ", end='')
            elif metric in ['detection_rate', 'false_alarm_rate']:
                print(f"{val:>23.2f}% | ", end='')
            else:
                print(f"{val:>24,} | ", end='')
        print()
    
    # Winner
    print("\n" + "="*80)
    best_model = max(results.items(), key=lambda x: x[1]['auc'])
    print(f"🏆 BEST MODEL: {best_model[0]}")
    print(f"   ROC-AUC: {best_model[1]['auc']:.4f}")
    print("="*80)

if __name__ == "__main__":
    main()