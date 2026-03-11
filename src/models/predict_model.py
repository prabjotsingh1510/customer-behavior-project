import os
import sys
import pandas as pd
import numpy as np
import joblib

# Ensure we can import our pipeline components
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data_pipeline.feature_engineering import generate_features

class PurchasePredictor:
    def __init__(self, model_dir='models/'):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, 'best_purchase_predictor.joblib')
        self.prep_path = os.path.join(model_dir, 'preprocessor.joblib')
        self.load_artifacts()

    def load_artifacts(self):
        if not os.path.exists(self.model_path) or not os.path.exists(self.prep_path):
            raise FileNotFoundError("Models not found. Train models first.")
            
        model_data = joblib.load(self.model_path)
        self.model = model_data['model']
        self.feature_names = model_data['features']
        
        prep_data = joblib.load(self.prep_path)
        # We assume prep_data is the dict saved via DataPreprocessor.save()
        
        # We need a small mock class to hold the preprocessor state if we aren't loading the full class instance
        from src.data_pipeline.preprocessing import DataPreprocessor
        self.preprocessor = DataPreprocessor()
        self.preprocessor.scaler = prep_data['scaler']
        self.preprocessor.label_encoders = prep_data['encoders']

    def predict(self, input_data: dict) -> dict:
        """
        Takes raw input dict, processes it, and returns prediction dict including SHAP values.
        """
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Add any missing expected columns with median/mode values or NaNs to avoid pipeline failure
        required_cols = self.preprocessor.categorical_features + self.preprocessor.numeric_features
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
        
        # Feature engineering
        df_feat = generate_features(df)
        
        # Preprocessing
        df_processed = self.preprocessor.transform(df_feat)
        
        # Ensure all required features are present
        for f in self.feature_names:
            if f not in df_processed.columns:
                df_processed[f] = 0
                
        X = df_processed[self.feature_names].fillna(0)
        
        # Predict
        prob = self.model.predict_proba(X)[0][1]
        
        risk_level = "High"
        if prob > 0.7:
            risk_level = "Low"
        elif prob > 0.4:
            risk_level = "Medium"
            
        return {
            "purchase_probability": round(float(prob), 4),
            "risk_level": risk_level,
            "processed_features": X.to_dict(orient='records')[0] # useful for SHAP in dashboard
        }

if __name__ == "__main__":
    predictor = PurchasePredictor()
    sample_input = {
        'Age': 30,
        'Gender': 'Female',
        'Item Purchased': 'Blouse',
        'Category': 'Clothing',
        'Purchase Amount (USD)': 50,
        'Location': 'New York',
        'Size': 'M',
        'Color': 'Red',
        'Season': 'Spring',
        'Review Rating': 4.5,
        'Subscription Status': 'Yes',
        'Shipping Type': 'Express',
        'Discount Applied': 'Yes',
        'Promo Code Used': 'Yes',
        'Previous Purchases': 20,
        'Payment Method': 'Credit Card',
        'Frequency of Purchases': 'Weekly'
    }
    
    result = predictor.predict(sample_input)
    print("Prediction Result:")
    print(result)
