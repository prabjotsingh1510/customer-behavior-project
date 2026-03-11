import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import joblib
import os
import sys

# Add root project path to import custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.data_pipeline.preprocessing import DataPreprocessor
from src.data_pipeline.feature_engineering import generate_features

def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulates a 'Will Purchase Again' binary target.
    Since the dataset doesn't have a definitive forward-looking target, we will construct one
    based on 'Previous Purchases' and 'Review Rating' as a proxy for the ML problem requirement.
    """
    df_new = df.copy()
    
    # Let's say high recent purchases + good rating = high probability of purchasing again.
    # In a real scenario, this label comes from historical fact. Here we build a robust synthetic target.
    score = (df_new['Previous Purchases'] / df_new['Previous Purchases'].max()) * 0.6
    
    if 'Review Rating' in df_new.columns:
        score += (df_new['Review Rating'].fillna(df_new['Review Rating'].median()) / 5.0) * 0.4
        
    # Introduce some noise and convert to binary threshold
    noise = np.random.normal(0, 0.1, size=len(df_new))
    final_score = score + noise
    
    df_new['Target_Purchase'] = (final_score > np.percentile(final_score, 50)).astype(int)
    return df_new

def train_prediction_models(data_path: str, model_dir: str):
    """
    Trains multiple models to predict purchase probability.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    print("Creating synthetic target...")
    df = create_target_variable(df)
    
    print("Engineering features...")
    df_feat = generate_features(df)
    
    print("Preprocessing data...")
    prep = DataPreprocessor()
    df_processed = prep.fit_transform(df_feat)
    
    # Feature Selection (Exclude Target and IDs)
    drop_cols = ['Customer ID', 'Target_Purchase']
    
    # We want to use the encoded/scaled features, not the raw categorical ones.
    # So we'll select everything that is a number, keeping only scaled/encoded variants of our main tools.
    features = [c for c in df_processed.select_dtypes(include=[np.number]).columns if c not in drop_cols and ('_Scaled' in c or '_Encoded' in c)]
    
    X = df_processed[features].fillna(0) # handles any edge unscaled nans
    y = df_processed['Target_Purchase']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model = None
    best_auc = 0
    best_name = ""
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        
        print(f"Accuracy:  {acc:.3f}")
        print(f"Precision: {prec:.3f}")
        print(f"Recall:    {rec:.3f}")
        print(f"ROC AUC:   {auc:.3f}")
        
        results[name] = {'acc': acc, 'prec': prec, 'rec': rec, 'auc': auc}
        
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_name = name
            
    print(f"\nBest Model: {best_name} with AUC = {best_auc:.3f}")
    
    os.makedirs(model_dir, exist_ok=True)
    best_model_path = os.path.join(model_dir, 'best_purchase_predictor.joblib')
    
    # Save the model and required features to regenerate input properly
    joblib.dump({
        'model': best_model, 
        'features': features,
        'model_name': best_name,
        'metrics': results[best_name]
    }, best_model_path)
    
    # We also need to save the preprocessor explicitly so predict API can use it
    prep_path = os.path.join(model_dir, 'preprocessor.joblib')
    prep.save(prep_path)
    
    print(f"Saved best model to {best_model_path}")
    print(f"Saved preprocessor to {prep_path}")
    
if __name__ == "__main__":
    train_prediction_models('data/raw/synthetic_data.csv', 'models/')
