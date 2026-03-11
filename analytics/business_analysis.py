import pandas as pd
from typing import Dict, Any

class BusinessAnalysis:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
    def generate_automated_insights(self) -> str:
        """Generate some high-level metrics for the API/Dashboard output."""
        if self.df.empty:
            return "Dataset is empty."
            
        total_cust = len(self.df)
        avg_purchase = float(self.df['Purchase Amount (USD)'].mean()) if 'Purchase Amount (USD)' in self.df.columns else 0.0
        
        return f"The platform currently tracks {total_cust} active customers with an average order value of £{avg_purchase:.2f}. " \
               "Our recent cohorts indicate steady retail activity across major demographic segments."
               
    def q3_top_products_by_rating(self) -> pd.DataFrame:
        if 'Item Purchased' in self.df.columns and 'Review Rating' in self.df.columns:
            return self.df.groupby('Item Purchased')['Review Rating'].mean().reset_index().sort_values('Review Rating', ascending=False).head(5)
        return pd.DataFrame()
        
    def q4_standard_vs_express_shipping(self) -> pd.DataFrame:
        if 'Shipping Type' in self.df.columns and 'Purchase Amount (USD)' in self.df.columns:
            return self.df.groupby('Shipping Type')['Purchase Amount (USD)'].sum().reset_index().sort_values('Purchase Amount (USD)', ascending=False)
        return pd.DataFrame()
        
    def q6_discount_rates_by_product(self) -> pd.DataFrame:
        if 'Item Purchased' in self.df.columns and 'Discount Applied' in self.df.columns:
            # Fake logic for discount attachment
            return self.df.groupby('Item Purchased')['Discount Applied'].apply(lambda x: (x == 'Yes').mean()).reset_index().rename(columns={'Discount Applied': 'Discount Rate'}).sort_values('Discount Rate', ascending=False).head(5)
        return pd.DataFrame()
        
    def q10_revenue_by_age_group(self) -> pd.DataFrame:
        if 'Age' in self.df.columns and 'Purchase Amount (USD)' in self.df.columns:
            df_copy = self.df.copy()
            df_copy['Age Group'] = pd.cut(df_copy['Age'], bins=[0, 25, 35, 45, 55, 100], labels=['<25', '26-35', '36-45', '46-55', '55+'])
            return df_copy.groupby('Age Group')['Purchase Amount (USD)'].sum().reset_index()
        return pd.DataFrame()
