import pandas as pd
import joblib
import json

def test_model():
    """Test the trained model"""
    print("="*80)
    print("🧪 TESTING FRAUD DETECTION MODEL")
    print("="*80)
    
    # Load model
    print("\n📂 Loading model...")
    model = joblib.load('models/fraud_model_cv.pkl')
    
    with open('models/model_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print("   ✅ Model loaded")
    print(f"   Training date: {metadata['training_date']}")
    print(f"   CV AUC: {metadata['cv_auc']:.4f}")
    
    # Load test data
    print("\n📂 Loading test data...")
    df = pd.read_csv("data/processed/merged_clean.csv")
    
    # Take a sample
    test_sample = df.sample(10, random_state=42)
    
    # Prepare features
    exclude_cols = ['target', 'transdate', 'transdatetime', 'transdate_dt', 'transdatetime_dt']
    X_test = test_sample[[c for c in df.columns if c not in exclude_cols]].copy()
    y_test = test_sample['target']
    
    # Handle categorical
    for col in X_test.columns:
        if X_test[col].dtype == 'object':
            X_test[col] = X_test[col].fillna("MISSING").astype(str)
    
    # Handle numeric
    numeric_cols = X_test.select_dtypes(include=['number']).columns
    X_test[numeric_cols] = X_test[numeric_cols].fillna(X_test[numeric_cols].median())
    
    # Predict
    print("\n🔮 Making predictions...")
    y_pred, y_pred_proba = model.predict(X_test)
    
    # Display results
    print("\n📊 Results:")
    print("="*80)
    
    results = pd.DataFrame({
        'Customer_ID': test_sample['cst_dim_id'].values,
        'Amount': test_sample['amount'].values,
        'True_Label': ['Fraud' if x == 1 else 'Normal' for x in y_test],
        'Predicted': ['Fraud' if x == 1 else 'Normal' for x in y_pred],
        'Fraud_Probability': [f"{x:.1%}" for x in y_pred_proba],
        'Correct': ['✅' if t == p else '❌' for t, p in zip(y_test, y_pred)]
    })
    
    print(results.to_string(index=False))
    
    accuracy = (y_test == y_pred).mean()
    print(f"\n🎯 Accuracy on sample: {accuracy:.1%}")
    
    print("\n✅ Test complete!")

if __name__ == "__main__":
    test_model()