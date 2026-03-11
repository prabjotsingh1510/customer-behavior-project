from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import os
import sys

# Ensure imports work from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.predict_model import PurchasePredictor
from analytics.business_analysis import BusinessAnalysis

app = FastAPI(
    title="Customer Intelligence API",
    description="API for customer behavior predictions and analytics",
    version="1.0.0"
)

# Initialize Predictor globally
try:
    predictor = PurchasePredictor(model_dir='models/')
except Exception as e:
    print(f"Warning: Model not loaded properly -> {e}")
    predictor = None

class CustomerData(BaseModel):
    Age: int
    Gender: str
    Item_Purchased: str
    Category: str
    Purchase_Amount_USD: float
    Location: str
    Size: str
    Color: str
    Season: str
    Review_Rating: float
    Subscription_Status: str
    Shipping_Type: str
    Discount_Applied: str
    Promo_Code_Used: str
    Previous_Purchases: int
    Payment_Method: str
    Frequency_of_Purchases: str

@app.get("/")
def home():
    return {"message": "Welcome to the Customer Intelligence API. Access /docs for documentation."}

@app.post("/predict_purchase")
def predict_purchase(customer: CustomerData):
    if not predictor:
        raise HTTPException(status_code=503, detail="Prediction models are not currently loaded.")
        
    # Map Pydantic model to names expected by the data pipeline
    input_dict = {
        'Age': customer.Age,
        'Gender': customer.Gender,
        'Item Purchased': customer.Item_Purchased,
        'Category': customer.Category,
        'Purchase Amount (USD)': customer.Purchase_Amount_USD,
        'Location': customer.Location,
        'Size': customer.Size,
        'Color': customer.Color,
        'Season': customer.Season,
        'Review Rating': customer.Review_Rating,
        'Subscription Status': customer.Subscription_Status,
        'Shipping Type': customer.Shipping_Type,
        'Discount Applied': customer.Discount_Applied,
        'Promo Code Used': customer.Promo_Code_Used,
        'Previous Purchases': customer.Previous_Purchases,
        'Payment Method': customer.Payment_Method,
        'Frequency of Purchases': customer.Frequency_of_Purchases
    }
    
    try:
        result = predictor.predict(input_dict)
        # Exclude processed_features from basic API response for cleanliness
        return {
            "purchase_probability": result["purchase_probability"],
            "risk_level": result["risk_level"]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/get_segments")
def get_segments():
    """Returns definitions of customer segments currently hardcoded for RFM logic demonstration."""
    return {
        "Champions": "Bought recently, buy often, and spend the most.",
        "Loyal Customers": "Buy on a regular basis. Responsive to promotions.",
        "Potential Loyalists": "Recent customers with average frequency.",
        "At Risk": "Spend good money and purchased often but long time ago.",
        "Lost Customers": "Lowest recency, frequency, and monetary scores."
    }

@app.get("/get_insights")
def get_insights():
    """Generates insights on the fly if original dataset is available, otherwise returns mocked data."""
    data_path = 'data/raw/synthetic_data.csv'
    if os.path.exists(data_path):
        try:
            df = pd.read_csv(data_path)
            ba = BusinessAnalysis(df)
            insights = ba.generate_automated_insights()
            return {"insights": insights}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    else:
        return {"insights": "Dataset not found. Please ensure data/raw/synthetic_data.csv exists."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
