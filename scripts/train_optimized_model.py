import pandas as pd
import numpy as np
from pathlib import Path
import json
import joblib
from datetime import datetime
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns

class FraudModelTrainer:
    """Optimized fraud detection model trainer"""
    
    def __init__(self):
        self.models = []
        self.best_threshold = 0.5
        self.feature_importance = None
        
    def prepare_features(self, df):
        """Prepare features for training"""
        print("\n🎯 Preparing features...")
        
        # Columns to exclude
        exclude_cols = [
            'target', 'transdate', 'transdatetime', 
            'transdate_dt', 'transdatetime_dt'
        ]
        
        # Get feature columns
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        X = df[feature_cols].copy()
        y = df['target'].copy()
        
        # Identify categorical columns
        cat_cols = []
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                cat_cols.append(col)
                X[col] = X[col].fillna("MISSING").astype(str)
        
        # Fill numeric NaN with median
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            X[col] = X[col].fillna(X[col].median())
        
        # Get categorical indices
        cat_indices = [X.columns.get_loc(c) for c in cat_cols]
        
        print(f"   Features: {X.shape[1]}")
        print(f"   Categorical: {len(cat_cols)}")
        print(f"   Samples: {len(X):,}")
        
        return X, y, cat_cols, cat_indices
    
    def train_single_model(self, X_train, y_train, X_val, y_val, cat_indices):
        """Train a single model"""
        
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
        
        return model
    
    def train_with_cv(self, X, y, cat_indices, n_splits=5):
        """Train with cross-validation"""
        print(f"\n🔄 Training with {n_splits}-fold CV...")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        oof_predictions = np.zeros(len(X))
        feature_importance_list = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\n{'='*60}")
            print(f"📁 Fold {fold + 1}/{n_splits}")
            print(f"{'='*60}")
            
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train model
            model = self.train_single_model(X_train, y_train, X_val, y_val, cat_indices)
            
            # Predict on validation
            oof_predictions[val_idx] = model.predict_proba(X_val)[:, 1]
            
            # Feature importance
            feature_importance_list.append(model.get_feature_importance())
            
            # Save model
            self.models.append(model)
            
            # Fold metrics
            fold_auc = roc_auc_score(y_val, oof_predictions[val_idx])
            print(f"\n✅ Fold {fold + 1} AUC: {fold_auc:.4f}")
        
        # Average feature importance
        self.feature_importance = pd.Series(
            np.mean(feature_importance_list, axis=0),
            index=X.columns
        ).sort_values(ascending=False)
        
        # Overall CV score
        cv_auc = roc_auc_score(y, oof_predictions)
        print(f"\n{'='*60}")
        print(f"🎯 Overall CV AUC: {cv_auc:.4f}")
        print(f"{'='*60}")
        
        return oof_predictions
    
    def optimize_threshold(self, y_true, y_pred_proba):
        """Find optimal threshold"""
        print("\n🎚️ Optimizing threshold...")
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        best_idx = np.argmax(f1_scores)
        self.best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        
        print(f"   Best threshold: {self.best_threshold:.3f}")
        print(f"   Best F1-score: {f1_scores[best_idx]:.3f}")
        
        return self.best_threshold
    
    def predict(self, X):
        """Predict using ensemble"""
        predictions = np.zeros(len(X))
        
        for model in self.models:
            predictions += model.predict_proba(X)[:, 1]
        
        predictions /= len(self.models)
        
        return (predictions > self.best_threshold).astype(int), predictions
    
    def evaluate(self, y_true, y_pred, y_pred_proba):
        """Evaluate model"""
        print("\n" + "="*80)
        print("📊 MODEL EVALUATION")
        print("="*80)
        
        # ROC-AUC
        auc_score = roc_auc_score(y_true, y_pred_proba)
        print(f"\n🎯 ROC-AUC: {auc_score:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Fraud']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print("\n🔢 Confusion Matrix:")
        print(cm)
        
        # Business metrics
        tn, fp, fn, tp = cm.ravel()
        print("\n💼 Business Metrics:")
        print(f"   True Negatives:  {tn:,} (correctly identified normal)")
        print(f"   False Positives: {fp:,} (false alarms)")
        print(f"   False Negatives: {fn:,} (missed fraud)")
        print(f"   True Positives:  {tp:,} (caught fraud)")
        print(f"   False Alarm Rate: {fp/(fp+tn)*100:.2f}%")
        print(f"   Fraud Detection Rate: {tp/(tp+fn)*100:.2f}%")
        
        return auc_score
    
    def plot_results(self, y_true, y_pred_proba):
        """Plot evaluation results"""
        print("\n📊 Creating visualizations...")
        
        Path('docs').mkdir(exist_ok=True)
        
        # ROC curve
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('docs/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ ROC curve saved")
        
        # Feature importance
        top_features = self.feature_importance.head(20)
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features.values)
        plt.yticks(range(len(top_features)), top_features.index)
        plt.xlabel('Importance')
        plt.title('Top 20 Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('docs/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✅ Feature importance saved")
    
    def save_model(self, X, cat_cols, cat_indices, metadata):
        """Save model and metadata"""
        print("\n💾 Saving model...")
        
        Path('models').mkdir(exist_ok=True)
        
        # Save ensemble
        joblib.dump(self, 'models/fraud_model_cv.pkl')
        print("   ✅ Model saved: models/fraud_model_cv.pkl")
        
        # Save metadata
        metadata['feature_names'] = list(X.columns)
        metadata['cat_features'] = cat_cols
        metadata['cat_indices'] = cat_indices
        metadata['best_threshold'] = float(self.best_threshold)
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print("   ✅ Metadata saved: models/model_metadata.json")
        
        # Save feature importance
        self.feature_importance.to_csv('models/feature_importance.csv', header=['importance'])
        print("   ✅ Feature importance saved")

def main():
    """Main training pipeline"""
    print("="*80)
    print("🚀 FRAUD DETECTION MODEL TRAINING")
    print("="*80)
    
    # Load prepared data
    print("\n📂 Loading prepared data...")
    df = pd.read_csv("data/processed/merged_clean.csv")
    print(f"   Loaded: {len(df):,} transactions")
    
    # Initialize trainer
    trainer = FraudModelTrainer()
    
    # Prepare features
    X, y, cat_cols, cat_indices = trainer.prepare_features(df)
    
    # Train with CV
    oof_predictions = trainer.train_with_cv(X, y, cat_indices, n_splits=5)
    
    # Optimize threshold
    trainer.optimize_threshold(y, oof_predictions)
    
    # Final predictions
    y_pred, y_pred_proba = trainer.predict(X)
    
    # Evaluate
    auc_score = trainer.evaluate(y, y_pred, y_pred_proba)
    
    # Plot results
    trainer.plot_results(y, y_pred_proba)
    
    # Save model
    metadata = {
        'training_date': datetime.now().isoformat(),
        'n_samples': len(X),
        'n_features': X.shape[1],
        'n_fraud': int(y.sum()),
        'fraud_rate': float(y.mean()),
        'cv_auc': float(auc_score),
        'n_folds': 5
    }
    
    trainer.save_model(X, cat_cols, cat_indices, metadata)
    
    # Summary
    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    print(f"\n📈 Final Metrics:")
    print(f"   CV ROC-AUC: {auc_score:.4f}")
    print(f"   Best Threshold: {trainer.best_threshold:.3f}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Models in Ensemble: {len(trainer.models)}")
    
    print(f"\n📁 Saved Files:")
    print(f"   - models/fraud_model_cv.pkl")
    print(f"   - models/model_metadata.json")
    print(f"   - models/feature_importance.csv")
    print(f"   - docs/roc_curve.png")
    print(f"   - docs/feature_importance.png")

if __name__ == "__main__":
    main()