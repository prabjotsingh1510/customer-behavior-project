import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import os
import sys

# Add root project path to import custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data_pipeline.preprocessing import DataPreprocessor
from src.data_pipeline.feature_engineering import generate_features

def train_segmentation_model(data_path: str, model_path: str):
    """
    Trains a K-Means clustering model for customer segmentation.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    print("Engineering features...")
    df_feat = generate_features(df)
    
    print("Preprocessing data...")
    prep = DataPreprocessor()
    df_processed = prep.fit_transform(df_feat)
    
    # Select features for clustering
    # We will use Age_Scaled, Purchase Amount (USD)_Scaled, Previous Purchases_Scaled, Review Rating_Scaled
    clustering_features = ['Age_Scaled', 'Purchase Amount (USD)_Scaled', 'Previous Purchases_Scaled', 'Review Rating_Scaled']
    
    # Ensure all features are present
    valid_features = [f for f in clustering_features if f in df_processed.columns]
    X = df_processed[valid_features]
    
    # Fill any remaining NaNs
    X = X.fillna(X.mean())

    print("Training K-Means (k=4)...")
    # Finding optimal K or setting a reasonable default like 4
    kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
    kmeans.fit(X)
    
    labels = kmeans.labels_
    try:
        score = silhouette_score(X, labels)
        print(f"Silhouette Score: {score:.3f}")
    except:
        pass
        
    df['Cluster'] = labels
    
    # Calculate cluster characteristics
    print("Cluster Characteristics:")
    cluster_summary = df.groupby('Cluster').mean(numeric_only=True)
    print(cluster_summary)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.save({'model': kmeans, 'features': valid_features, 'preprocessor_state': {'scaler': prep.scaler, 'encoders': prep.label_encoders}}, model_path)
    print(f"Model saved to {model_path}")
    
if __name__ == "__main__":
    train_segmentation_model('data/raw/synthetic_data.csv', 'models/kmeans_segmentation.joblib')
