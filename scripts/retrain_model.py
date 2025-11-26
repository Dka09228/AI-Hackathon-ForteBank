import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from catboost import CatBoostClassifier
from pathlib import Path

class ModelRetrainer:
    """Incremental model training"""
    
    def __init__(self, base_model_path='models/fraud_model_cv.pkl'):
        """Load existing model"""
        print("📂 Loading existing model...")
        self.trainer = joblib.load(base_model_path)
        
        with open('models/model_metadata.json', 'r') as f:
            self.metadata = json.load(f)
        
        print(f"   ✅ Loaded model trained on {self.metadata['training_date']}")
        print(f"   Original CV AUC: {self.metadata['cv_auc']:.4f}")
    
    def load_new_data(self, new_data_path):
        """Load new data for retraining"""
        print(f"\n📂 Loading new data from: {new_data_path}")
        df = pd.read_csv(new_data_path)
        print(f"   New transactions: {len(df):,}")
        print(f"   New fraud cases: {df['target'].sum():,}")
        return df
    
    def prepare_features(self, df):
        """Prepare features (same as original training)"""
        exclude_cols = ['target', 'transdate', 'transdatetime', 'transdate_dt', 'transdatetime_dt']
        X = df[[c for c in df.columns if c not in exclude_cols]].copy()
        y = df['target'].copy()
        
        # Handle categorical
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = X[col].fillna("MISSING").astype(str)
        
        # Handle numeric
        numeric_cols = X.select_dtypes(include=['number']).columns
        X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
        
        return X, y
    
    def incremental_train(self, X_new, y_new):
        """Train on new data using warm start"""
        print("\n🔄 Incremental training on new data...")
        
        cat_indices = self.metadata.get('cat_indices', [])
        
        for i, model in enumerate(self.trainer.models):
            print(f"\n📌 Updating model {i+1}/{len(self.trainer.models)}...")
            
            # Calculate class weights for new data
            fraud_count = y_new.sum()
            normal_count = len(y_new) - fraud_count
            fraud_weight = normal_count / fraud_count if fraud_count > 0 else 10.0
            
            # Create new model with warm start
            new_model = CatBoostClassifier(
                iterations=500,  # Fewer iterations for incremental
                depth=8,
                learning_rate=0.03,  # Lower learning rate
                loss_function='Logloss',
                eval_metric='AUC',
                class_weights={0: 1.0, 1: fraud_weight},
                random_seed=42,
                verbose=50,
                task_type='CPU'
            )
            
            # Train with warm start from existing model
            new_model.fit(
                X_new, y_new,
                cat_features=cat_indices,
                init_model=model  # Warm start!
            )
            
            # Update model
            self.trainer.models[i] = new_model
        
        print("\n✅ Incremental training complete!")
    
    def full_retrain(self, X_all, y_all):
        """Full retraining on all data (old + new)"""
        print("\n🔄 Full retraining on combined data...")
        
        from sklearn.model_selection import StratifiedKFold
        
        cat_indices = self.metadata.get('cat_indices', [])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        new_models = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
            print(f"\n📁 Fold {fold + 1}/5")
            
            X_train, X_val = X_all.iloc[train_idx].copy(), X_all.iloc[val_idx].copy()
            y_train, y_val = y_all.iloc[train_idx], y_all.iloc[val_idx]
            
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
            
            new_models.append(model)
        
        # Update models
        self.trainer.models = new_models
        print("\n✅ Full retraining complete!")
    
    def save_retrained_model(self, X, version="v2"):
        """Save retrained model"""
        print(f"\n💾 Saving retrained model ({version})...")
        
        # Update metadata
        self.metadata['retrain_date'] = datetime.now().isoformat()
        self.metadata['version'] = version
        self.metadata['n_samples'] = len(X)
        
        # Save model
        model_path = f'models/fraud_model_cv_{version}.pkl'
        joblib.dump(self.trainer, model_path)
        print(f"   ✅ Model saved: {model_path}")
        
        # Save metadata
        metadata_path = f'models/model_metadata_{version}.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"   ✅ Metadata saved: {metadata_path}")
        
        # Keep backup of original
        print(f"\n📦 Original model preserved at: models/fraud_model_cv.pkl")

def main():
    """Main retraining pipeline"""
    print("="*80)
    print("🔄 MODEL RETRAINING")
    print("="*80)
    
    print("\nChoose retraining strategy:")
    print("1. Incremental training (faster, on new data only)")
    print("2. Full retraining (slower, on all data - RECOMMENDED)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    # Initialize retrainer
    retrainer = ModelRetrainer()
    
    # For this example, we'll use the same data
    # In production, you'd have new data
    print("\n⚠️  NOTE: In production, you would load NEW fraud data here")
    print("For demo, we'll simulate by using existing data with some noise")
    
    df = pd.read_csv("data/processed/merged_clean.csv")
    
    if choice == "1":
        # Incremental training
        print("\n🔄 Performing incremental training...")
        
        # Simulate new data (last 20% of dataset)
        split_idx = int(len(df) * 0.8)
        new_df = df.iloc[split_idx:].copy()
        
        X_new, y_new = retrainer.prepare_features(new_df)
        retrainer.incremental_train(X_new, y_new)
        
    else:
        # Full retraining
        print("\n🔄 Performing full retraining...")
        
        X_all, y_all = retrainer.prepare_features(df)
        retrainer.full_retrain(X_all, y_all)
    
    # Save
    retrainer.save_retrained_model(df, version="v2")
    
    print("\n" + "="*80)
    print("✅ RETRAINING COMPLETE!")
    print("="*80)
    print("\n📁 New files created:")
    print("   - models/fraud_model_cv_v2.pkl")
    print("   - models/model_metadata_v2.json")
    print("\n💡 Next steps:")
    print("   1. Run validate_model.py to check performance")
    print("   2. Compare with original model")
    print("   3. Deploy new version if better")

if __name__ == "__main__":
    main()