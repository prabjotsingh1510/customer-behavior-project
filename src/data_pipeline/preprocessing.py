import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, List, Dict
import joblib

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.numeric_features = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']
        self.categorical_features = ['Gender', 'Item Purchased', 'Category', 'Location', 'Size', 'Color', 
                                   'Season', 'Subscription Status', 'Shipping Type', 'Discount Applied', 
                                   'Promo Code Used', 'Payment Method', 'Frequency of Purchases']

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Loads dataset from CSV."""
        return pd.read_csv(filepath)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handles missing values and basic cleaning."""
        df_clean = df.copy()
        
        # Fill missing review ratings with median
        if 'Review Rating' in df_clean.columns:
            median_rating = df_clean['Review Rating'].median()
            df_clean['Review Rating'].fillna(median_rating, inplace=True)
            
        return df_clean

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits encoders/scalers and transforms the data."""
        df_processed = df.copy()
        
        # Ensure cleaning
        df_processed = self.clean_data(df_processed)

        # Encode categorical variables
        for col in self.categorical_features:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[f'{col}_Encoded'] = le.fit_transform(df_processed[col].astype(str))
                self.label_encoders[col] = le

        # Scale numeric variables
        existing_numeric = [col for col in self.numeric_features if col in df_processed.columns]
        if existing_numeric:
            df_processed[[f'{col}_Scaled' for col in existing_numeric]] = self.scaler.fit_transform(df_processed[existing_numeric])

        return df_processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms new data using fitted encoders/scalers."""
        df_processed = df.copy()
        df_processed = self.clean_data(df_processed)

        for col in self.categorical_features:
            if col in df_processed.columns and col in self.label_encoders:
                # Handle unseen labels gracefully (e.g. Map to generic or mode if needed)
                # For simplicity here, we assume categories match
                le = self.label_encoders[col]
                # Map unknown classes to a default or -1 to avoid errors
                known_classes = set(le.classes_)
                df_processed[col] = df_processed[col].apply(lambda x: x if x in known_classes else le.classes_[0])
                df_processed[f'{col}_Encoded'] = le.transform(df_processed[col].astype(str))

        existing_numeric = [col for col in self.numeric_features if col in df_processed.columns]
        if existing_numeric:
            df_processed[[f'{col}_Scaled' for col in existing_numeric]] = self.scaler.transform(df_processed[existing_numeric])

        return df_processed
        
    def save(self, filepath: str):
        """Save preprocessor state."""
        joblib.dump({'scaler': self.scaler, 'encoders': self.label_encoders}, filepath)
        
    def load(self, filepath: str):
        """Load preprocessor state."""
        state = joblib.load(filepath)
        self.scaler = state['scaler']
        self.label_encoders = state['encoders']

if __name__ == "__main__":
    prep = DataPreprocessor()
    print("DataPreprocessor initialized.")
