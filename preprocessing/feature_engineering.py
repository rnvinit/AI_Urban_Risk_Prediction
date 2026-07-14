"""
Feature Engineering Script
Creates features for machine learning model
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def create_features(df):
    """Create additional features from date"""
    df['date'] = pd.to_datetime(df['date'])
    
    # Time-based features
    df['day_of_week'] = df['date'].dt.dayofweek  # Monday=0, Sunday=6
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    
    # Seasonal features
    df['season'] = df['month'].map({
        12: 0, 1: 0, 2: 0,  # Winter
        3: 1, 4: 1, 5: 1,   # Spring
        6: 2, 7: 2, 8: 2,   # Summer
        9: 3, 10: 3, 11: 3  # Fall
    })
    
    # Cyclical encoding for day_of_week and month
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    return df

def main():
    """Main feature engineering function"""
    print("=" * 60)
    print("🔧 FEATURE ENGINEERING")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/processed/urban_risk_daily.csv')
    print(f"📊 Loaded {len(df)} records")
    
    # Create features
    df = create_features(df)
    
    # One-hot encode borough
    borough_dummies = pd.get_dummies(df['borough'], prefix='borough')
    df = pd.concat([df, borough_dummies], axis=1)
    
    # Encode target variable
    le = LabelEncoder()
    df['risk_level_encoded'] = le.fit_transform(df['risk_level'])  # Low=0, Medium=1, High=2
    
    # Select features for training (remove unnecessary columns)
    features_to_drop = ['date', 'borough', 'risk_level', 'risk_score']
    df_features = df.drop(features_to_drop, axis=1)
    
    # Save feature set
    output_file = 'data/processed/urban_risk_features.csv'
    df_features.to_csv(output_file, index=False)
    
    print("\n" + "=" * 60)
    print("✅ FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(f"📊 Feature file saved: {output_file}")
    print(f"📊 Number of features: {len(df_features.columns) - 1}")
    print(f"📊 Number of samples: {len(df_features)}")
    print(f"📊 Feature names: {df_features.columns.tolist()}")
    print("\nNext step: Run 'python models/train_model.py'")

if __name__ == "__main__":
    main()