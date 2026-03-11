import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()

def generate_synthetic_data(num_rows: int = 1000) -> pd.DataFrame:
    """
    Generates a synthetic customer behavior dataset resembling the original data.
    """
    Faker.seed(42)
    np.random.seed(42)
    random.seed(42)

    genders = ['Male', 'Female']
    items = ['Blouse', 'Sweater', 'Jeans', 'Sandals', 'Sneakers', 'Shirt', 'Shorts', 'Coat', 'Handbag', 'Shoes', 'Dress', 'Skirt', 'Sunglasses', 'Pants', 'Jacket', 'Hoodie', 'Jewelry', 'Scarf', 'Hat', 'Socks', 'Belt', 'Backpack', 'Gloves', 'Boots']
    categories = ['Clothing', 'Footwear', 'Outerwear', 'Accessories']
    
    # Simple mapping for better realistic generation
    item_category_map = {
        'Blouse': 'Clothing', 'Sweater': 'Clothing', 'Jeans': 'Clothing', 
        'Shirt': 'Clothing', 'Shorts': 'Clothing', 'Dress': 'Clothing', 
        'Skirt': 'Clothing', 'Pants': 'Clothing', 'Hoodie': 'Clothing', 'Socks': 'Clothing',
        'Sandals': 'Footwear', 'Sneakers': 'Footwear', 'Shoes': 'Footwear', 'Boots': 'Footwear',
        'Coat': 'Outerwear', 'Jacket': 'Outerwear',
        'Handbag': 'Accessories', 'Sunglasses': 'Accessories', 'Jewelry': 'Accessories', 
        'Scarf': 'Accessories', 'Hat': 'Accessories', 'Belt': 'Accessories', 
        'Backpack': 'Accessories', 'Gloves': 'Accessories'
    }

    locations = [fake.state() for _ in range(50)]
    sizes = ['S', 'M', 'L', 'XL']
    colors = ['Gray', 'Maroon', 'Turquoise', 'White', 'Black', 'Pink', 'Purple', 'Olive', 'Gold', 'Violet', 'Teal', 'Lavender', 'Green', 'Charcoal', 'Silver', 'Red', 'Cyan', 'Brown', 'Yellow', 'Peach', 'Orange', 'Indigo', 'Magenta', 'Beige', 'Blue']
    seasons = ['Winter', 'Spring', 'Summer', 'Fall']
    shipping_types = ['Express', 'Free Shipping', 'Next Day Air', 'Standard', '2-Day Shipping', 'Store Pickup']
    payment_methods = ['Venmo', 'Cash', 'Credit Card', 'PayPal', 'Bank Transfer', 'Debit Card']
    frequencies = ['Fortnightly', 'Weekly', 'Annually', 'Quarterly', 'Bi-Weekly', 'Monthly', 'Every 3 Months']
    
    data = []
    
    for i in range(1, num_rows + 1):
        item = random.choice(items)
        category = item_category_map[item]
        
        row = {
            'Customer ID': i,
            'Age': np.random.randint(18, 71),
            'Gender': random.choice(genders),
            'Item Purchased': item,
            'Category': category,
            'Purchase Amount (USD)': np.random.randint(20, 101),
            'Location': random.choice(locations),
            'Size': random.choice(sizes),
            'Color': random.choice(colors),
            'Season': random.choice(seasons),
            'Review Rating': round(np.random.uniform(2.5, 5.0), 1),
            'Subscription Status': random.choice(['Yes', 'No']),
            'Shipping Type': random.choice(shipping_types),
            'Discount Applied': random.choice(['Yes', 'No']),
            'Promo Code Used': random.choice(['Yes', 'No']),
            'Previous Purchases': np.random.randint(1, 51),
            'Payment Method': random.choice(payment_methods),
            'Frequency of Purchases': random.choice(frequencies)
        }
        data.append(row)
        
    df = pd.DataFrame(data)
    
    # Introduce ~3% missing values in 'Review Rating'
    mask = np.random.rand(len(df)) < 0.03
    df.loc[mask, 'Review Rating'] = np.nan
    
    return df

if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Generate Synthetic Customer Data")
    parser.add_argument('--rows', type=int, default=1000, help='Number of rows to generate')
    parser.add_argument('--output', type=str, default='data/raw/synthetic_data.csv', help='Output file path')
    
    args = parser.parse_args()
    
    print(f"Generating {args.rows} rows of synthetic data...")
    df = generate_synthetic_data(args.rows)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Data saved to {args.output}")
