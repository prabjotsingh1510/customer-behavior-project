import pandas as pd
import numpy as np

def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates new features based on existing data.
    """
    df_feat = df.copy()

    # Create age groups
    bins = [18, 25, 35, 45, 55, 65, 100]
    labels = ['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    if 'Age' in df_feat.columns:
        df_feat['Age Group'] = pd.cut(df_feat['Age'], bins=bins, labels=labels, right=False)

    # Convert Frequency of Purchases to a numeric proxy (Purchases per year roughly)
    frequency_map = {
        'Weekly': 52,
        'Bi-Weekly': 26,
        'Fortnightly': 26,
        'Monthly': 12,
        'Every 3 Months': 4,
        'Quarterly': 4,
        'Annually': 1
    }
    if 'Frequency of Purchases' in df_feat.columns:
        df_feat['Frequency_Numeric'] = df_feat['Frequency of Purchases'].map(frequency_map)

    # Estimate Total Lifetime Value (Proxy)
    if 'Previous Purchases' in df_feat.columns and 'Purchase Amount (USD)' in df_feat.columns:
        df_feat['LTV_Proxy'] = df_feat['Previous Purchases'] * df_feat['Purchase Amount (USD)']

    return df_feat

if __name__ == "__main__":
    print("Feature Engineering Module Ready.")
