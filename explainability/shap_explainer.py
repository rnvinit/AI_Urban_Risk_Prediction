# """
# SHAP Explainability Script
# Generates SHAP explanations for model predictions
# """

# import pandas as pd
# import numpy as np
# import shap
# import joblib
# import matplotlib.pyplot as plt
# import warnings
# warnings.filterwarnings('ignore')

# def generate_shap_explanations():
#     """Generate SHAP explanations"""
#     print("=" * 60)
#     print("📊 SHAP EXPLANATIONS")
#     print("=" * 60)
    
#     # Load model and data
#     model = joblib.load('models/risk_model.pkl')
#     feature_names = joblib.load('models/feature_names.pkl')
#     df = pd.read_csv('data/processed/urban_risk_features.csv')
    
#     X = df.drop('risk_level_encoded', axis=1)
#     print(f"📊 Loaded {len(X)} samples with {len(X.columns)} features")
    
#     # Create SHAP explainer
#     print("\n🔄 Creating SHAP explainer...")
#     explainer = shap.TreeExplainer(model)
    
#     # Generate SHAP values for sample
#     sample_size = min(100, len(X))
#     X_sample = X.sample(n=sample_size, random_state=42)
#     shap_values = explainer.shap_values(X_sample)
    
#     # Summary plot
#     print("📊 Generating SHAP summary plot...")
#     plt.figure(figsize=(10, 8))
#     shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
#     plt.title('SHAP Feature Importance Summary')
#     plt.tight_layout()
#     plt.savefig('explainability/shap_summary.png', dpi=100, bbox_inches='tight')
#     plt.close()
#     print("✅ Summary plot saved: explainability/shap_summary.png")
    
#     # Bar plot
#     print("📊 Generating SHAP bar plot...")
#     plt.figure(figsize=(10, 6))
#     shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
#                      plot_type='bar', show=False)
#     plt.title('SHAP Feature Importance (Bar)')
#     plt.tight_layout()
#     plt.savefig('explainability/shap_bar.png', dpi=100, bbox_inches='tight')
#     plt.close()
#     print("✅ Bar plot saved: explainability/shap_bar.png")
    
#     # Force plot for single prediction
#     print("📊 Generating force plot...")
#     if len(X_sample) > 0:
#         idx = 0
#         plt.figure(figsize=(12, 4))
#         shap.force_plot(explainer.expected_value[0], shap_values[0][idx,:], 
#                        X_sample.iloc[idx,:], feature_names=feature_names, 
#                        matplotlib=True, show=False)
#         plt.title('SHAP Force Plot (Sample Prediction)')
#         plt.tight_layout()
#         plt.savefig('explainability/force_plot.png', dpi=100, bbox_inches='tight')
#         plt.close()
#         print("✅ Force plot saved: explainability/force_plot.png")
    
#     print("\n" + "=" * 60)
#     print("✅ SHAP EXPLANATIONS COMPLETE")
#     print("=" * 60)

# if __name__ == "__main__":
#     generate_shap_explanations()

#==========================================================================================

"""
SHAP Explainability Script
Generates SHAP explanations for model predictions without indexing errors
"""

import os
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def generate_shap_explanations():
    print("=" * 60)
    print("📊 SHAP EXPLANATIONS")
    print("=" * 60)
    
    # Load model and feature names artifact safely
    model = joblib.load('models/risk_model.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    df = pd.read_csv('data/processed/urban_risk_features.csv')
    
    # Strip target variables to perfectly line up columns with training features list
    columns_to_drop = ['risk_level_encoded', 'injured', 'killed', 'crime_count', 'collision_severity', 'risk_score']
    X = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    # Force absolute matching order to eliminate downstream index confusion
    X = X[feature_names]
    print(f"📊 Matrix aligned: {X.shape[0]} samples with {len(X.columns)} features")
    
    print("\n🔄 Initializing SHAP Explainer...")
    explainer = shap.TreeExplainer(model)
    
    # Sample subset for fast explainer generation bounds
    sample_size = min(100, len(X))
    X_sample = X.sample(n=sample_size, random_state=42)
    
    # Compute explainer output matrix values
    shap_values = explainer.shap_values(X_sample)
    
    # Resolve multi-class array structure mapping
    # For a Random Forest Classifier with 3 classes, shap_values is an array of shape (samples, features, classes) 
    # or a list of 3 arrays of shape (samples, features). We isolate class 0 (Low Risk baseline) for global trends.
    if isinstance(shap_values, list):
        shap_matrix = shap_values[0]
    elif len(shap_values.shape) == 3:
        shap_matrix = shap_values[:, :, 0]
    else:
        shap_matrix = shap_values
        
    os.makedirs('explainability', exist_ok=True)
    
    # 1. Summary Beeswarm Plot
    print("📊 Generating SHAP summary plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_sample, feature_names=feature_names, show=False)
    plt.title('SHAP Feature Importance Summary (Class 0)', fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig('explainability/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Summary plot saved: explainability/shap_summary.png")
    
    # 2. Summary Bar Plot
    print("📊 Generating SHAP bar plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_sample, feature_names=feature_names, plot_type='bar', show=False)
    plt.title('SHAP Global Feature Impact (Bar)', fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig('explainability/shap_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Bar plot saved: explainability/shap_bar.png")
    
    # 3. Single Instance Local Force Plot
    print("📊 Generating force plot...")
    if len(X_sample) > 0:
        idx = 0
        plt.figure(figsize=(12, 4))
        
        # Isolate the exact vector array and matching single row array matrix slice
        single_shap = shap_matrix[idx, :]
        single_features = X_sample.iloc[idx, :].values
        
        expected_val = explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value

        shap.force_plot(
            expected_val, 
            single_shap, 
            single_features, 
            feature_names=feature_names, 
            matplotlib=True, 
            show=False
        )
        plt.title('SHAP Local Force Plot (Sample Instance)', fontsize=12, pad=25)
        plt.tight_layout()
        plt.savefig('explainability/force_plot.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Force plot saved: explainability/force_plot.png")
    
    print("\n" + "=" * 60)
    print("✅ ALL SHAP GRAPHICS GENERATED COMPLETELY")
    print("=" * 60)

if __name__ == "__main__":
    generate_shap_explanations()