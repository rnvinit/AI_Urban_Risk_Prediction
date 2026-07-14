# """
# Random Forest Model Training Script
# Trains and saves the risk prediction model
# """

# import pandas as pd
# import numpy as np
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
# import joblib
# import warnings
# warnings.filterwarnings('ignore')

# def train_model():
#     """Train the Random Forest model"""
#     print("=" * 60)
#     print("🤖 MODEL TRAINING")
#     print("=" * 60)
    
#     # Load feature data
#     df = pd.read_csv('data/processed/urban_risk_features.csv')
#     print(f"📊 Loaded {len(df)} records with {len(df.columns)-1} features")
    
#     # Separate features and target
#     X = df.drop('risk_level_encoded', axis=1)
#     y = df['risk_level_encoded']
    
#     # Split data
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )
#     print(f"📊 Training set: {len(X_train)} samples")
#     print(f"📊 Testing set: {len(X_test)} samples")
    
#     # Train model with optimized parameters
#     print("\n🔄 Training Random Forest...")
#     rf = RandomForestClassifier(
#         n_estimators=100,
#         max_depth=15,
#         min_samples_split=10,
#         min_samples_leaf=5,
#         random_state=42,
#         n_jobs=-1
#     )
#     rf.fit(X_train, y_train)
    
#     # Cross-validation
#     cv_scores = cross_val_score(rf, X_train, y_train, cv=5)
#     print(f"📊 Cross-validation scores: {cv_scores}")
#     print(f"📊 Mean CV score: {cv_scores.mean():.4f}")
    
#     # Evaluate on test set
#     y_pred = rf.predict(X_test)
#     accuracy = accuracy_score(y_test, y_pred)
    
#     print("\n" + "=" * 60)
#     print("📊 MODEL PERFORMANCE")
#     print("=" * 60)
#     print(f"✅ Accuracy: {accuracy:.4f}")
#     print(f"\nClassification Report:")
#     print(classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))
    
#     # Save model
#     joblib.dump(rf, 'models/risk_model.pkl')
#     joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')
#     print("\n💾 Model saved to: models/risk_model.pkl")
#     print("💾 Feature names saved to: models/feature_names.pkl")
    
#     # Feature importance
#     feature_importance = pd.DataFrame({
#         'feature': X.columns,
#         'importance': rf.feature_importances_
#     }).sort_values('importance', ascending=False)
    
#     print("\n📊 Top 10 Important Features:")
#     print(feature_importance.head(10).to_string(index=False))
    
#     return rf, X.columns.tolist()

# if __name__ == "__main__":
#     train_model()


#=========================================================================

"""
Random Forest Model Training Script
Trains and saves the leakage-free risk prediction model
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_model():
    """Train the Random Forest model"""
    print("=" * 60)
    print("🤖 MODEL TRAINING (LEAKAGE-FREE)")
    print("=" * 60)
    
    # Load feature data
    df = pd.read_csv('data/processed/urban_risk_features.csv')
    
    # Define look-ahead bias target columns to drop aggressively
    columns_to_drop = [
        'risk_level_encoded', 'injured', 'killed', 
        'crime_count', 'collision_severity', 'risk_score'
    ]
    
    # Separate features and target securely
    X = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    y = df['risk_level_encoded']
    
    print(f"📊 Loaded {len(df)} records with {len(X.columns)} valid training features")
    
    # Split data using stratify to keep class distributions balanced
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"📊 Training set: {len(X_train)} samples")
    print(f"📊 Testing set: {len(X_test)} samples")
    
    # Train model with optimized parameters
    print("\n🔄 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    
    # Cross-validation
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5)
    print(f"📊 Cross-validation scores: {cv_scores}")
    print(f"📊 Mean CV score: {cv_scores.mean():.4f}")
    
    # Evaluate on test set
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "=" * 60)
    print("📊 MODEL PERFORMANCE")
    print("=" * 60)
    print(f"✅ Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))
    
    # Save model
    joblib.dump(rf, 'models/risk_model.pkl')
    joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')
    print("\n💾 Model saved to: models/risk_model.pkl")
    print("💾 Feature names saved to: models/feature_names.pkl")
    
    # Feature importance tracking matrix
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n📊 Top 10 Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return rf, X.columns.tolist()

if __name__ == "__main__":
    train_model()