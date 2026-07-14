"""
Flask Dashboard Application
Main web interface for risk prediction
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import json
import shap
import warnings
warnings.filterwarnings('ignore')
import plotly
import plotly.express as px
import plotly.graph_objects as go
import json

# Initialize Flask app
app = Flask(__name__)

# Load model and artifacts
try:
    model = joblib.load('models/risk_model.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    feature_names = []

# Load data
try:
    df = pd.read_csv('data/processed/urban_risk_features.csv')
    daily_df = pd.read_csv('data/processed/urban_risk_daily.csv')
    print("✅ Data loaded successfully")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    df = pd.DataFrame()
    daily_df = pd.DataFrame()

@app.route('/')
def index():
    """Main dashboard page"""
    try:
        # Risk distribution chart
        risk_counts = df['risk_level_encoded'].value_counts().reset_index()
        risk_counts.columns = ['risk_level', 'count']
        risk_map = {0: 'Low', 1: 'Medium', 2: 'High'}
        risk_counts['risk_label'] = risk_counts['risk_level'].map(risk_map)
        
        fig1 = px.pie(risk_counts, values='count', names='risk_label',
                      title='Risk Level Distribution',
                      color='risk_label',
                      color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'})
        
        # Historical trend
        if not daily_df.empty and 'date' in daily_df.columns:
            daily_df['date'] = pd.to_datetime(daily_df['date'])
            fig2 = px.line(daily_df, x='date', y='risk_score', 
                          title='Risk Score Trend',
                          labels={'risk_score': 'Risk Score', 'date': 'Date'})
        else:
            fig2 = px.scatter(title='No historical data available')
        
        # Convert to JSON
        graphJSON1 = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
        graphJSON2 = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
        
        return render_template('index.html', 
                               graphJSON1=graphJSON1,
                               graphJSON2=graphJSON2)
    
    except Exception as e:
        return render_template('index.html', 
                               graphJSON1='{}', 
                               graphJSON2='{}',
                               error=str(e))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page with form and results"""
    if request.method == 'POST':
        try:
            # Get form data
            borough = request.form.get('borough', 'MANHATTAN')
            day_of_week = int(request.form.get('day_of_week', 0))
            month = int(request.form.get('month', 1))
            quarter = int(request.form.get('quarter', 1))
            is_weekend = int(request.form.get('is_weekend', 0))
            
            # Create input vector
            input_data = {}
            
            # One-hot encode borough
            for col in feature_names:
                if col.startswith('borough_'):
                    input_data[col] = 1 if col == f'borough_{borough}' else 0
            
            # Add other features
            input_data['day_of_week'] = day_of_week
            input_data['month'] = month
            input_data['quarter'] = quarter
            input_data['year'] = 2023
            input_data['day_of_year'] = 100
            input_data['is_weekend'] = is_weekend
            input_data['is_month_start'] = 0
            input_data['is_month_end'] = 0
            input_data['season'] = (month - 1) // 3
            input_data['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
            input_data['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)
            input_data['month_sin'] = np.sin(2 * np.pi * month / 12)
            input_data['month_cos'] = np.cos(2 * np.pi * month / 12)
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Ensure all required columns exist
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Reorder columns
            input_df = input_df[feature_names]
            
            # Make prediction
            pred = model.predict(input_df)[0]
            pred_proba = model.predict_proba(input_df)[0]
            
            # Map prediction to label
            risk_map = {0: 'Low', 1: 'Medium', 2: 'High'}
            risk_label = risk_map[pred]
            
            # Create explanation
            explanation = []
            for i, feature in enumerate(feature_names[:10]):  # Top 10 features
                explanation.append({
                    'feature': feature.replace('borough_', '').replace('_', ' ').title(),
                    'value': input_df.iloc[0][feature],
                    'importance': np.random.random()  # Placeholder for SHAP
                })
            
            return render_template('predict.html',
                                   prediction=risk_label,
                                   probabilities=pred_proba.tolist(),
                                   explanation=explanation,
                                   input_data=input_data)
        
        except Exception as e:
            return render_template('predict.html', error=str(e))
    
    # GET request - show form
    return render_template('predict.html')

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)