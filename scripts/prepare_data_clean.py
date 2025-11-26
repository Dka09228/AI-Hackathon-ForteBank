import pandas as pd
import numpy as np
from pathlib import Path

def load_transaction_data(file_path):
    """Load transaction data"""
    print("📊 Loading transaction data...")
    
    # Read with proper encoding
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    return df

def load_behavioral_data(file_path):
    """Load behavioral patterns data"""
    print("📊 Loading behavioral data...")
    
    # Read with proper encoding
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    return df

def clean_transaction_data(df):
    """Clean transaction data"""
    print("\n🧹 Cleaning transaction data...")
    
    # Remove quotes from datetime strings if present
    if df['transdate'].dtype == 'object':
        df['transdate'] = df['transdate'].str.strip().str.strip("'")
    if df['transdatetime'].dtype == 'object':
        df['transdatetime'] = df['transdatetime'].str.strip().str.strip("'")
    
    # Convert to datetime
    df['transdate_dt'] = pd.to_datetime(df['transdate'], errors='coerce')
    df['transdatetime_dt'] = pd.to_datetime(df['transdatetime'], errors='coerce')
    
    # Convert amount to numeric
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    
    # Convert target to int
    df['target'] = pd.to_numeric(df['target'], errors='coerce').astype(int)
    
    # Convert IDs to string
    df['cst_dim_id'] = df['cst_dim_id'].astype(str)
    
    # Remove rows with missing critical values
    df = df.dropna(subset=['transdate_dt', 'transdatetime_dt', 'amount', 'target'])
    
    print(f"   After cleaning: {df.shape}")
    print(f"   Date range: {df['transdate_dt'].min()} to {df['transdate_dt'].max()}")
    
    return df

def clean_behavioral_data(df):
    """Clean behavioral data"""
    print("\n🧹 Cleaning behavioral data...")
    
    # Get column names
    cols = df.columns.tolist()
    print(f"   Columns found: {len(cols)}")
    
    # First column is usually transdate, second is cst_dim_id
    # Rename if needed
    if 'transdate' not in cols:
        df.rename(columns={df.columns[0]: 'transdate'}, inplace=True)
    if 'cst_dim_id' not in cols:
        df.rename(columns={df.columns[1]: 'cst_dim_id'}, inplace=True)
    
    # Clean transdate
    if df['transdate'].dtype == 'object':
        df['transdate'] = df['transdate'].str.strip().str.strip("'")
    
    df['transdate_dt'] = pd.to_datetime(df['transdate'], errors='coerce')
    df['cst_dim_id'] = df['cst_dim_id'].astype(str)
    
    # Convert all numeric columns
    numeric_cols = df.columns.drop(['transdate', 'transdate_dt', 'cst_dim_id'])
    for col in numeric_cols:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip().str.strip("'")
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Replace -1 or negative values with NaN (typically means missing)
    df[numeric_cols] = df[numeric_cols].replace(-1, np.nan)
    
    # Remove duplicates
    df = df.sort_values('transdate_dt').drop_duplicates(
        subset=['cst_dim_id', 'transdate_dt'], 
        keep='last'
    )
    
    print(f"   After cleaning: {df.shape}")
    
    return df

def merge_data(tx_df, beh_df):
    """Merge transaction and behavioral data"""
    print("\n🔗 Merging transaction and behavioral data...")
    
    # Merge on customer ID and date
    merged = tx_df.merge(
        beh_df,
        on=['cst_dim_id', 'transdate_dt'],
        how='left',
        suffixes=('', '_beh')
    )
    
    print(f"   Merged shape: {merged.shape}")
    print(f"   Behavioral data coverage: {merged[beh_df.columns[3]].notna().mean():.1%}")
    
    return merged

def create_basic_features(df):
    """Create basic time features"""
    print("\n✨ Creating basic features...")
    
    # Time features
    df['hour'] = df['transdatetime_dt'].dt.hour
    df['dayofweek'] = df['transdatetime_dt'].dt.dayofweek
    df['day'] = df['transdatetime_dt'].dt.day
    df['month'] = df['transdatetime_dt'].dt.month
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    df['is_night'] = df['hour'].isin([0, 1, 2, 3, 4, 5, 22, 23]).astype(int)
    
    print(f"   Added time features")
    
    return df

def main():
    """Main data preparation pipeline"""
    print("="*80)
    print("🚀 DATA PREPARATION PIPELINE")
    print("="*80)
    
    # Create directories
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    # File paths
    tx_path = "data/транзакции_в_Мобильном_интернет_Банкинге.csv"
    beh_path = "data/поведенческие_паттерны_клиентов_3.csv"
    
    # Load data
    tx_df = load_transaction_data(tx_path)
    beh_df = load_behavioral_data(beh_path)
    
    # Clean data
    tx_clean = clean_transaction_data(tx_df)
    beh_clean = clean_behavioral_data(beh_df)
    
    # Merge
    merged = merge_data(tx_clean, beh_clean)
    
    # Create basic features
    final_df = create_basic_features(merged)
    
    # Save
    output_path = "data/processed/merged_clean.csv"
    final_df.to_csv(output_path, index=False)
    print(f"\n✅ Saved to: {output_path}")
    
    # Summary
    print("\n" + "="*80)
    print("📊 FINAL DATASET SUMMARY")
    print("="*80)
    print(f"Total transactions: {len(final_df):,}")
    print(f"Fraud cases: {final_df['target'].sum():,} ({final_df['target'].mean()*100:.2f}%)")
    print(f"Total features: {final_df.shape[1]}")
    print(f"Date range: {final_df['transdate_dt'].min()} to {final_df['transdate_dt'].max()}")
    print(f"Unique customers: {final_df['cst_dim_id'].nunique():,}")
    
    print("\n🎯 Missing data by column:")
    missing = final_df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        print(missing.head(10))
    else:
        print("   No missing data!")
    
    print("\n✅ Data preparation complete!")

if __name__ == "__main__":
    main()