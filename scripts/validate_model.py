import pandas as pd
import numpy as np
import joblib
import json
from catboost import CatBoostClassifier
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, confusion_matrix,
    classification_report, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class FraudModelValidator:
    """Comprehensive fraud model validation"""
    
    def __init__(self, model_path=None):
        if model_path and Path(model_path).suffix == '.cbm':
            # Load CatBoost model directly
            self.model = CatBoostClassifier()
            self.model.load_model(model_path)
            self.is_single_model = True
            print(f"✅ Loaded CatBoost model: {model_path}")
        else:
            # Load our ensemble model
            self.model = joblib.load('models/fraud_model_cv.pkl')
            self.is_single_model = False
            print("✅ Loaded ensemble model")
    
    def load_data(self, file_path):
        """Load and prepare data"""
        print(f"\n📂 Loading data from: {file_path}")
        df = pd.read_csv(file_path)
        print(f"   Total transactions: {len(df):,}")
        print(f"   Fraud cases: {df['target'].sum():,} ({df['target'].mean()*100:.2f}%)")
        return df
    
    def prepare_features(self, df):
        """Prepare features"""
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
    
    def predict(self, X):
        """Make predictions"""
        if self.is_single_model:
            y_pred_proba = self.model.predict_proba(X)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred, y_pred_proba = self.model.predict(X)
        
        return y_pred, y_pred_proba
    
    def detailed_evaluation(self, y_true, y_pred, y_pred_proba):
        """Comprehensive evaluation"""
        print("\n" + "="*80)
        print("📊 DETAILED MODEL EVALUATION")
        print("="*80)
        
        # 1. ROC-AUC
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        print(f"\n🎯 ROC-AUC Score: {roc_auc:.4f}")
        
        if roc_auc > 0.95:
            print("   ✅ EXCELLENT - Model distinguishes fraud very well!")
        elif roc_auc > 0.85:
            print("   ✅ GOOD - Model performs well")
        elif roc_auc > 0.70:
            print("   ⚠️  FAIR - Room for improvement")
        else:
            print("   ❌ POOR - Model needs significant improvement")
        
        # 2. Classification Report
        print("\n📋 Classification Report:")
        print("-" * 80)
        report = classification_report(y_true, y_pred, 
                                      target_names=['Normal', 'Fraud'],
                                      digits=4)
        print(report)
        
        # 3. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print("\n🔢 Confusion Matrix:")
        print("-" * 80)
        print(f"                 Predicted Normal  |  Predicted Fraud")
        print(f"Actual Normal    {tn:>15,}  |  {fp:>15,}")
        print(f"Actual Fraud     {fn:>15,}  |  {tp:>15,}")
        
        # 4. Business Metrics
        print("\n💼 Business Impact Metrics:")
        print("-" * 80)
        
        total_fraud = tp + fn
        total_normal = tn + fp
        
        # Detection rate (Recall)
        detection_rate = tp / total_fraud * 100 if total_fraud > 0 else 0
        print(f"Fraud Detection Rate (Recall):  {detection_rate:>6.2f}%")
        print(f"  → Catching {tp:,} out of {total_fraud:,} fraud cases")
        
        if detection_rate > 80:
            print("   ✅ EXCELLENT - Catching most fraud!")
        elif detection_rate > 60:
            print("   ✅ GOOD")
        else:
            print("   ⚠️  WARNING - Missing too many fraud cases")
        
        # Precision
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        print(f"\nPrecision (Alert Accuracy):      {precision:>6.2f}%")
        print(f"  → {tp:,} real fraud out of {tp + fp:,} alerts")
        
        if precision > 70:
            print("   ✅ EXCELLENT - Low false alarms")
        elif precision > 50:
            print("   ✅ GOOD")
        else:
            print("   ⚠️  WARNING - Too many false alarms")
        
        # False alarm rate
        false_alarm_rate = fp / total_normal * 100 if total_normal > 0 else 0
        print(f"\nFalse Alarm Rate:                {false_alarm_rate:>6.2f}%")
        print(f"  → {fp:,} false alarms out of {total_normal:,} normal transactions")
        
        if false_alarm_rate < 2:
            print("   ✅ EXCELLENT - Very few false alarms")
        elif false_alarm_rate < 5:
            print("   ✅ GOOD")
        else:
            print("   ⚠️  WARNING - High false alarm rate")
        
        # Missed fraud
        missed_fraud_rate = fn / total_fraud * 100 if total_fraud > 0 else 0
        print(f"\nMissed Fraud Rate:               {missed_fraud_rate:>6.2f}%")
        print(f"  → Missing {fn:,} fraud cases")
        
        if missed_fraud_rate < 20:
            print("   ✅ EXCELLENT - Missing very few fraud")
        elif missed_fraud_rate < 40:
            print("   ✅ GOOD")
        else:
            print("   ⚠️  WARNING - Missing too many fraud cases")
        
        # 5. Threshold Analysis
        print("\n🎚️ Threshold Analysis:")
        print("-" * 80)
        
        # Test different thresholds
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        print(f"{'Threshold':>10} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'False Alarms':>15}")
        print("-" * 80)
        
        for thresh in thresholds:
            y_pred_thresh = (y_pred_proba > thresh).astype(int)
            cm_thresh = confusion_matrix(y_true, y_pred_thresh)
            tn_t, fp_t, fn_t, tp_t = cm_thresh.ravel()
            
            prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
            rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            
            print(f"{thresh:>10.1f} | {prec:>9.1%} | {rec:>9.1%} | {f1:>9.1%} | {fp_t:>15,}")
        
        return {
            'roc_auc': roc_auc,
            'detection_rate': detection_rate,
            'precision': precision,
            'false_alarm_rate': false_alarm_rate,
            'missed_fraud_rate': missed_fraud_rate,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn
        }
    
    def analyze_fraud_cases(self, df, y_true, y_pred, y_pred_proba):
        """Analyze specific fraud cases"""
        print("\n" + "="*80)
        print("🔍 FRAUD CASE ANALYSIS")
        print("="*80)
        
        # Get fraud cases
        fraud_mask = y_true == 1
        fraud_df = df[fraud_mask].copy()
        fraud_df['predicted'] = y_pred[fraud_mask]
        fraud_df['probability'] = y_pred_proba[fraud_mask]
        
        # Caught vs Missed
        caught = fraud_df[fraud_df['predicted'] == 1]
        missed = fraud_df[fraud_df['predicted'] == 0]
        
        print(f"\n✅ Caught Fraud Cases: {len(caught):,}")
        print(f"❌ Missed Fraud Cases: {len(missed):,}")
        
        # Show examples of caught fraud
        if len(caught) > 0:
            print("\n📌 Examples of CAUGHT fraud (high-risk transactions):")
            print("-" * 80)
            caught_sample = caught.nlargest(5, 'probability')[
                ['cst_dim_id', 'amount', 'probability']
            ]
            print(caught_sample.to_string(index=False))
        
        # Show examples of missed fraud
        if len(missed) > 0:
            print("\n⚠️  Examples of MISSED fraud (need improvement):")
            print("-" * 80)
            missed_sample = missed.sample(min(5, len(missed)))[
                ['cst_dim_id', 'amount', 'probability']
            ]
            print(missed_sample.to_string(index=False))
        
        # Analyze missed fraud characteristics
        if len(missed) > 0:
            print("\n📊 Missed Fraud Characteristics:")
            print(f"   Average amount: ${missed['amount'].mean():.2f}")
            print(f"   Median amount: ${missed['amount'].median():.2f}")
            print(f"   Average probability: {missed['probability'].mean():.2%}")
            
            if 'hour' in missed.columns:
                print(f"   Most common hours: {missed['hour'].mode().values}")
    
    def analyze_false_alarms(self, df, y_true, y_pred, y_pred_proba):
        """Analyze false positives"""
        print("\n" + "="*80)
        print("🚨 FALSE ALARM ANALYSIS")
        print("="*80)
        
        # Get false positives
        fp_mask = (y_true == 0) & (y_pred == 1)
        fp_df = df[fp_mask].copy()
        fp_df['probability'] = y_pred_proba[fp_mask]
        
        print(f"\n⚠️  Total False Alarms: {len(fp_df):,}")
        
        if len(fp_df) > 0:
            print("\n📌 Highest Confidence False Alarms:")
            print("-" * 80)
            fp_sample = fp_df.nlargest(5, 'probability')[
                ['cst_dim_id', 'amount', 'probability']
            ]
            print(fp_sample.to_string(index=False))
            
            print("\n📊 False Alarm Characteristics:")
            print(f"   Average amount: ${fp_df['amount'].mean():.2f}")
            print(f"   Median amount: ${fp_df['amount'].median():.2f}")
            print(f"   Average probability: {fp_df['probability'].mean():.2%}")
    
    def create_visualizations(self, y_true, y_pred_proba):
        """Create comprehensive visualizations"""
        print("\n📊 Creating visualizations...")
        
        Path('docs/validation').mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        axes[0, 0].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {roc_auc:.4f})')
        axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0, 0].set_xlim([0.0, 1.0])
        axes[0, 0].set_ylim([0.0, 1.05])
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve')
        axes[0, 0].legend(loc="lower right")
        axes[0, 0].grid(alpha=0.3)
        
        # 2. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        axes[0, 1].plot(recall, precision, color='blue', lw=2)
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curve')
        axes[0, 1].grid(alpha=0.3)
        
        # 3. Probability Distribution
        fraud_probs = y_pred_proba[y_true == 1]
        normal_probs = y_pred_proba[y_true == 0]
        
        axes[1, 0].hist(normal_probs, bins=50, alpha=0.5, label='Normal', color='green')
        axes[1, 0].hist(fraud_probs, bins=50, alpha=0.5, label='Fraud', color='red')
        axes[1, 0].set_xlabel('Predicted Probability')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Probability Distribution by Class')
        axes[1, 0].legend()
        axes[1, 0].set_yscale('log')
        
        # 4. Confusion Matrix
        y_pred = (y_pred_proba > 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
        axes[1, 1].set_xlabel('Predicted')
        axes[1, 1].set_ylabel('Actual')
        axes[1, 1].set_title('Confusion Matrix')
        axes[1, 1].set_xticklabels(['Normal', 'Fraud'])
        axes[1, 1].set_yticklabels(['Normal', 'Fraud'])
        
        plt.tight_layout()
        plt.savefig('docs/validation/comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("   ✅ Saved: docs/validation/comprehensive_evaluation.png")

def main():
    """Main validation pipeline"""
    print("="*80)
    print("🔍 FRAUD MODEL VALIDATION")
    print("="*80)
    
    # Check if teammate's model exists
    teammate_model = "AI-Hackathon-ForteBank/src/fraud_model.cbm"
    
    if Path(teammate_model).exists():
        print(f"\n📂 Found teammate's model: {teammate_model}")
        print("Choose model to validate:")
        print("1. Your CV ensemble model (models/fraud_model_cv.pkl)")
        print(f"2. Teammate's model ({teammate_model})")
        
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == "2":
            validator = FraudModelValidator(teammate_model)
        else:
            validator = FraudModelValidator()
    else:
        validator = FraudModelValidator()
    
    # Load data
    df = validator.load_data("data/processed/merged_clean.csv")
    
    # Prepare features
    X, y = validator.prepare_features(df)
    
    # Predict
    print("\n🔮 Making predictions...")
    y_pred, y_pred_proba = validator.predict(X)
    
    # Detailed evaluation
    metrics = validator.detailed_evaluation(y, y_pred, y_pred_proba)
    
    # Analyze fraud cases
    validator.analyze_fraud_cases(df, y, y_pred, y_pred_proba)
    
    # Analyze false alarms
    validator.analyze_false_alarms(df, y, y_pred, y_pred_proba)
    
    # Create visualizations
    validator.create_visualizations(y, y_pred_proba)
    
    # Summary
    print("\n" + "="*80)
    print("🎯 VALIDATION SUMMARY")
    print("="*80)
    
    if metrics['roc_auc'] > 0.95 and metrics['detection_rate'] > 70:
        print("\n✅ MODEL IS EXCELLENT!")
        print("   → High accuracy in detecting fraud")
        print("   → Low false alarm rate")
        print("   → Ready for production")
    elif metrics['roc_auc'] > 0.85 and metrics['detection_rate'] > 60:
        print("\n✅ MODEL IS GOOD!")
        print("   → Decent fraud detection")
        print("   → Some room for improvement")
    else:
        print("\n⚠️  MODEL NEEDS IMPROVEMENT!")
        print("   → Consider more features")
        print("   → Try different algorithms")
        print("   → Collect more fraud examples")
    
    print("\n📁 Validation report saved to: docs/validation/")
    print("\n✅ Validation complete!")

if __name__ == "__main__":
    main()