"""
Model Validation Utilities
"""

from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

class FraudModelValidator:
    """Validate fraud detection models"""
    
    def __init__(self, model):
        self.model = model
    
    def evaluate(self, y_true, y_pred, y_pred_proba):
        """Comprehensive evaluation"""
        print("\n" + "="*80)
        print("📊 MODEL EVALUATION")
        print("="*80)
        
        # ROC-AUC
        auc = roc_auc_score(y_true, y_pred_proba)
        print(f"\n🎯 ROC-AUC: {auc:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Fraud']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print("\n💼 Business Metrics:")
        print(f"   Fraud Detection Rate: {tp/(tp+fn)*100:.1f}%")
        print(f"   False Alarm Rate: {fp/(fp+tn)*100:.1f}%")
        
        return auc