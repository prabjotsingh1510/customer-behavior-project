import pandas as pd
import numpy as np

class RFMAnalysis:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
    def get_segment_distribution(self) -> pd.DataFrame:
        """Mock RFM segment distribution."""
        segments = ['Champions', 'Loyal Customers', 'Potential Loyalists', 'At Risk', 'Lost Customers']
        # Generate random distribution roughly matching total customers
        total = len(self.df) if not self.df.empty else 1000
        
        counts = [int(total * 0.15), int(total * 0.25), int(total * 0.3), int(total * 0.2), int(total * 0.1)]
        counts[-1] += total - sum(counts) # Adjust for rounding errors
        
        return pd.DataFrame({'Segment': segments, 'Count': counts})
