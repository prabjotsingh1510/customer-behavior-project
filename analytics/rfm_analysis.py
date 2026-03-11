import pandas as pd

class RFMAnalysis:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
    def calculate_rfm(self) -> pd.DataFrame:
        """
        Calculates RFM metrics and assigns segments.
        Recency is not available explicitly, so we will use a proxy or omit it if not available.
        Since we have 'Frequency of Purchases' and 'Previous Purchases', we can build an FM segmentation
        which maps cleanly to Champion, Loyal, etc.
        """
        rfm = self.df[['Customer ID', 'Previous Purchases', 'Purchase Amount (USD)']].copy()
        
        # Calculate scores using quantiles
        rfm['F_Score'] = pd.qcut(rfm['Previous Purchases'].rank(method='first'), q=4, labels=[1, 2, 3, 4])
        rfm['M_Score'] = pd.qcut(rfm['Purchase Amount (USD)'].rank(method='first'), q=4, labels=[1, 2, 3, 4])
        
        # Combine into an FM segment (instead of RFM for this specific dataset)
        rfm['FM_Score'] = rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
        
        # Segment rules based on FM
        def get_segment(f, m):
            f, m = int(f), int(m)
            if f >= 4 and m >= 4:
                return 'Champions'
            elif f >= 3 and m >= 3:
                return 'Loyal Customers'
            elif (f >= 3 and m <= 2) or (f <= 2 and m >= 3):
                return 'Potential Loyalists'
            elif f == 2 and m == 2:
                return 'At Risk'
            else:
                return 'Lost Customers'
                
        rfm['Segment'] = rfm.apply(lambda row: get_segment(row['F_Score'], row['M_Score']), axis=1)
        
        return rfm

    def get_segment_distribution(self) -> pd.DataFrame:
        rfm = self.calculate_rfm()
        dist = rfm['Segment'].value_counts().reset_index()
        dist.columns = ['Segment', 'Count']
        return dist

if __name__ == "__main__":
    print("RFM Analysis Module Ready.")
