"""
Advanced Feature Engineering for Fraud Detection
"""

import pandas as pd
import numpy as np
from datetime import datetime

class AdvancedFeatureEngineer:
    """Create advanced features for fraud detection"""
    
    def __init__(self):
        self.feature_names = []
    
    def create_temporal_features(self, df):
        """Create time-based features"""
        print("⏰ Creating temporal features...")
        
        # Basic time features
        df['hour'] = df['transdatetime_dt'].dt.hour
        df['dayofweek'] = df['transdatetime_dt'].dt.dayofweek
        df['day'] = df['transdatetime_dt'].dt.day
        df['month'] = df['transdatetime_dt'].dt.month
        df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        df['is_night'] = df['hour'].isin(list(range(0, 6)) + [22, 23]).astype(int)
        df['is_business_hours'] = df['hour'].between(9, 17).astype(int)
        
        return df
    
    def create_amount_features(self, df):
        """Create transaction amount features"""
        print("💰 Creating amount features...")
        
        # User-level aggregations
        user_stats = df.groupby('cst_dim_id')['amount'].agg([
            'mean', 'std', 'min', 'max', 'median'
        ]).add_prefix('user_amount_')
        
        df = df.merge(user_stats, on='cst_dim_id', how='left')
        
        # Amount vs user average
        df['amount_vs_user_mean'] = df['amount'] / (df['user_amount_mean'] + 1)
        df['amount_zscore'] = (df['amount'] - df['user_amount_mean']) / (df['user_amount_std'] + 1)
        
        # Round amounts (often fraud)
        df['is_round_amount'] = (df['amount'] % 1000 == 0).astype(int)
        df['is_very_round'] = (df['amount'] % 10000 == 0).astype(int)
        
        # Amount log
        df['amount_log'] = np.log1p(df['amount'])
        
        return df
    
    def create_velocity_features(self, df):
        """Create transaction velocity features"""
        print("🚀 Creating velocity features...")
        
        # Sort by user and time
        df = df.sort_values(['cst_dim_id', 'transdatetime_dt'])
        
        # Time since last transaction
        df['time_since_last_tx'] = df.groupby('cst_dim_id')['transdatetime_dt'].diff().dt.total_seconds()
        df['time_since_last_tx'] = df['time_since_last_tx'].fillna(86400)  # 1 day default
        
        # Count transactions in time windows
        df['tx_count_last_10min'] = df.groupby('cst_dim_id')['transdatetime_dt'].rolling(
            '10min', on='transdatetime_dt'
        ).count().reset_index(drop=True)
        
        df['tx_count_last_hour'] = df.groupby('cst_dim_id')['transdatetime_dt'].rolling(
            '1H', on='transdatetime_dt'
        ).count().reset_index(drop=True)
        
        return df
    
    def create_behavioral_features(self, df):
        """Create behavioral pattern features"""
        print("🧠 Creating behavioral features...")
        
        # Login trend
        if 'logins_last_7days' in df.columns and 'logins_last_30days' in df.columns:
            df['login_trend_7_vs_30'] = df['logins_last_7days'] / (df['logins_last_30days'] + 1)
            
            # Unusual login activity
            df['login_spike'] = (df['login_trend_7_vs_30'] > 2).astype(int)
            df['login_drop'] = (df['login_trend_7_vs_30'] < 0.5).astype(int)
        
        # Device changes
        if 'monthly_os_changes' in df.columns:
            df['high_os_changes'] = (df['monthly_os_changes'] > 2).astype(int)
        
        if 'monthly_phone_model_changes' in df.columns:
            df['high_device_changes'] = (df['monthly_phone_model_changes'] > 1).astype(int)
        
        return df
    
    def create_interaction_features(self, df):
        """Create interaction features"""
        print("🔗 Creating interaction features...")
        
        # Amount × Time interactions
        df['amount_x_hour'] = df['amount'] * df['hour']
        df['amount_x_is_night'] = df['amount'] * df['is_night']
        
        # Amount × Behavioral interactions
        if 'logins_last_7days' in df.columns:
            df['amount_x_login_freq'] = df['amount'] * df['logins_last_7days']
        
        return df
    
    def create_risk_scores(self, df):
        """Create composite risk scores"""
        print("⚠️ Creating risk scores...")
        
        # Time risk
        df['time_risk'] = (df['is_night'] * 0.5 + (1 - df['is_business_hours']) * 0.3)
        
        # Amount risk
        df['amount_risk'] = (
            (df['is_round_amount'] * 0.3) +
            (df.get('amount_zscore', 0).clip(-3, 3).abs() / 3 * 0.7)
        )
        
        # Behavioral risk
        if 'login_spike' in df.columns and 'login_drop' in df.columns:
            df['behavior_risk'] = (df['login_spike'] * 0.4 + df['login_drop'] * 0.3)
        else:
            df['behavior_risk'] = 0
        
        # Composite risk
        df['composite_risk_score'] = (
            df['time_risk'] * 0.25 +
            df['amount_risk'] * 0.4 +
            df['behavior_risk'] * 0.35
        )
        
        return df
    
    def fit_transform(self, df):
        """Apply all feature engineering"""
        print("\n" + "="*80)
        print("🎨 ADVANCED FEATURE ENGINEERING")
        print("="*80)
        
        original_features = df.shape[1]
        
        # Create features
        df = self.create_temporal_features(df)
        df = self.create_amount_features(df)
        df = self.create_velocity_features(df)
        df = self.create_behavioral_features(df)
        df = self.create_interaction_features(df)
        df = self.create_risk_scores(df)
        
        new_features = df.shape[1] - original_features
        
        print(f"\n✅ Feature engineering complete!")
        print(f"   Original features: {original_features}")
        print(f"   New features: {new_features}")
        print(f"   Total features: {df.shape[1]}")
        
        return df