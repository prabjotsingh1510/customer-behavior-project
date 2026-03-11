import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys
import matplotlib.pyplot as plt
import joblib

# Try importing shap, handle missing gracefully if needed
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Ensure imports work from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset_generator import generate_synthetic_data
from analytics.business_analysis import BusinessAnalysis
from analytics.rfm_analysis import RFMAnalysis
from src.models.predict_model import PurchasePredictor

# Page config
st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        color: #2E86AB;
        margin-bottom: 0px;
    }
    .sub-header {
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        color: #6C7A89;
        margin-top: -10px;
        margin-bottom: 30px;
    }
    .stButton>button {
        background-color: #2E86AB;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #1a5f7a;
        transform: translateY(-2px);
    }
    .metric-card {
        background: linear-gradient(135deg, #f6f8fd 0%, #f1f5f9 100%);
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e1e7ec;
    }
</style>
""", unsafe_allow_html=True)

# State Management
if 'data' not in st.session_state:
    if os.path.exists('data/raw/synthetic_data.csv'):
        st.session_state['data'] = pd.read_csv('data/raw/synthetic_data.csv')
    else:
        st.session_state['data'] = None

if 'predictor' not in st.session_state:
    try:
        st.session_state['predictor'] = PurchasePredictor(model_dir='models/')
    except:
        st.session_state['predictor'] = None

# Sidebar Navigation
st.sidebar.title("Navigation 🧭")
page = st.sidebar.radio("Go to", 
    ["🏠 Home / Data Upload", 
     "📊 Exploratory Data Analysis", 
     "🎯 Segment & RFM Analysis", 
     "🔮 Purchase Prediction & SHAP",
     "💡 Business Insights",
     "🔌 API Documentation"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Status 🟢")
data_status = "Loaded ✅" if st.session_state['data'] is not None else "Missing ❌"
model_status = "Loaded ✅" if st.session_state['predictor'] is not None else "Missing ❌"
st.sidebar.write(f"Dataset: **{data_status}**")
st.sidebar.write(f"Models: **{model_status}**")

# Page: Home / Data Upload
if page == "🏠 Home / Data Upload":
    st.markdown('<h1 class="main-header">Customer Intelligence Platform</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered insights, segmentation, and predictions.</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Generate Synthetic Data")
        st.write("Generate a synthetic customer behavior dataset to explore the platform capabilities instantly.")
        num_rows = st.selectbox("Select Dataset Size", [1000, 10000, 50000])
        if st.button("Generate Dataset"):
            with st.spinner("Generating data..."):
                os.makedirs('data/raw', exist_ok=True)
                df = generate_synthetic_data(num_rows)
                df.to_csv('data/raw/synthetic_data.csv', index=False)
                st.session_state['data'] = df
            st.success(f"Generated {num_rows} rows successfully!")
            
    with col2:
        st.markdown("### Or Upload Data")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            os.makedirs('data/raw', exist_ok=True)
            df.to_csv('data/raw/synthetic_data.csv', index=False)
            st.session_state['data'] = df
            st.success("Uploaded successfully!")

    if st.session_state['data'] is not None:
        st.markdown("### Data Preview")
        st.dataframe(st.session_state['data'].head(10))

# Page: Exploratory Data Analysis
elif page == "📊 Exploratory Data Analysis":
    st.markdown('<h1 class="main-header">Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    
    if st.session_state['data'] is None:
        st.warning("Please upload or generate data first on the Home page.")
    else:
        df = st.session_state['data']
        
        # Top level metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{len(df):,}")
        c2.metric("Avg Age", f"{df['Age'].mean():.1f}")
        c3.metric("Total Revenue", f"${df['Purchase Amount (USD)'].sum():,.2f}")
        c4.metric("Avg Rating", f"{df['Review Rating'].mean():.2f}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Gender Distribution")
            fig = px.pie(df, names='Gender', hole=0.4, color_discrete_sequence=['#2E86AB', '#F24236'])
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("#### Top 10 Product Categories")
            cat_counts = df['Category'].value_counts().reset_index()
            cat_counts.columns = ['Category', 'Count']
            fig3 = px.bar(cat_counts, x='Count', y='Category', orientation='h', color='Category')
            st.plotly_chart(fig3, use_container_width=True)
            
        with col2:
            st.markdown("#### Age Distribution")
            fig2 = px.histogram(df, x='Age', nbins=20, color_discrete_sequence=['#4B1D52'])
            st.plotly_chart(fig2, use_container_width=True)
            
            st.markdown("#### Purchase Amount by Payment Method")
            fig4 = px.box(df, x='Payment Method', y='Purchase Amount (USD)', color='Payment Method')
            st.plotly_chart(fig4, use_container_width=True)

# Page: Segment & RFM Analysis
elif page == "🎯 Segment & RFM Analysis":
    st.markdown('<h1 class="main-header">Customer Segmentation & RFM</h1>', unsafe_allow_html=True)
    
    if st.session_state['data'] is None:
        st.warning("Please upload or generate data first on the Home page.")
    else:
        df = st.session_state['data']
        
        st.markdown("### Expected RFM Segments (FM Model proxy)")
        with st.spinner("Calculating segments..."):
            rfm = RFMAnalysis(df)
            dist = rfm.get_segment_distribution()
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(dist, hide_index=True)
            with col2:
                fig = px.treemap(dist, path=['Segment'], values='Count', color='Count', color_continuous_scale='Blues')
                st.plotly_chart(fig, use_container_width=True)
                
        st.markdown("---")
        st.markdown("### K-Means Clustering Results")
        if os.path.exists('models/kmeans_segmentation.joblib'):
            kmeans_data = joblib.load('models/kmeans_segmentation.joblib')
            # For visualization, we will plot Purchase Amount vs Previous Purchases 
            try:
                # We expect the cluster column to exist if training was run on the same dataset. 
                # Otherwise, predict using the loaded model.
                from src.data_pipeline.preprocessing import DataPreprocessor
                from src.data_pipeline.feature_engineering import generate_features
                
                df_feat = generate_features(df)
                prep = DataPreprocessor()
                prep.scaler = kmeans_data['preprocessor_state']['scaler']
                prep.label_encoders = kmeans_data['preprocessor_state']['encoders']
                
                df_processed = prep.transform(df_feat)
                X = df_processed[kmeans_data['features']].fillna(0)
                clusters = kmeans_data['model'].predict(X)
                df['KMeans_Cluster'] = [f"Cluster {c}" for c in clusters]
                
                fig = px.scatter(df, x='Age', y='Purchase Amount (USD)', color='KMeans_Cluster', 
                                 size='Previous Purchases', hover_data=['Item Purchased'])
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Could not generate cluster scatter plot: {e}")
        else:
            st.info("K-Means Model not found. Train models first.")

# Page: Purchase Prediction & SHAP
elif page == "🔮 Purchase Prediction & SHAP":
    st.markdown('<h1 class="main-header">Purchase Prediction Pipeline</h1>', unsafe_allow_html=True)
    
    if st.session_state['predictor'] is None:
        st.error("Prediction model not found. Ensure models are trained and available in 'models/' directory.")
    else:
        st.markdown("Use this form to input customer details and predict their likelihood of making another purchase, along with a SHAP explanation.")
        
        # Form
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Age", min_value=18, max_value=120, value=30)
            gender = c2.selectbox("Gender", ["Male", "Female"])
            item = c3.selectbox("Item Purchased", ['Blouse', 'Sweater', 'Jeans', 'Sandals', 'Sneakers', 'Shirt', 'Shorts', 'Coat', 'Handbag', 'Shoes', 'Dress', 'Skirt', 'Sunglasses', 'Pants', 'Jacket', 'Hoodie', 'Jewelry', 'Scarf', 'Hat', 'Socks', 'Belt', 'Backpack', 'Gloves', 'Boots'])
            
            cat = c1.selectbox("Category", ['Clothing', 'Footwear', 'Outerwear', 'Accessories'])
            amount = c2.number_input("Purchase Amount (USD)", min_value=0.0, value=50.0)
            loc = c3.text_input("Location", value="New York")
            
            size = c1.selectbox("Size", ["S", "M", "L", "XL"])
            color = c2.selectbox("Color", ["Red", "Blue", "Green", "Black", "White", "Gray"])
            season = c3.selectbox("Season", ["Spring", "Summer", "Fall", "Winter"])
            
            rating = c1.slider("Review Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
            subs = c2.selectbox("Subscription Status", ["Yes", "No"])
            shipping = c3.selectbox("Shipping Type", ["Standard", "Express", "Free Shipping", "Next Day Air", "2-Day Shipping", "Store Pickup"])
            
            disc = c1.selectbox("Discount Applied", ["Yes", "No"])
            promo = c2.selectbox("Promo Code Used", ["Yes", "No"])
            prev_purchases = c3.number_input("Previous Purchases", min_value=0, value=20)
            
            payment = c1.selectbox("Payment Method", ['Credit Card', 'PayPal', 'Cash', 'Bank Transfer', 'Venmo', 'Debit Card'])
            freq = c2.selectbox("Frequency of Purchases", ['Weekly', 'Bi-Weekly', 'Fortnightly', 'Monthly', 'Quarterly', 'Annually', 'Every 3 Months'])
            
            submitted = st.form_submit_button("Predict Probability")
            
        if submitted:
            input_dict = {
                'Age': age, 'Gender': gender, 'Item Purchased': item, 'Category': cat, 'Purchase Amount (USD)': amount,
                'Location': loc, 'Size': size, 'Color': color, 'Season': season, 'Review Rating': rating,
                'Subscription Status': subs, 'Shipping Type': shipping, 'Discount Applied': disc, 
                'Promo Code Used': promo, 'Previous Purchases': prev_purchases, 'Payment Method': payment,
                'Frequency of Purchases': freq
            }
            
            with st.spinner("Processing..."):
                result = st.session_state['predictor'].predict(input_dict)
                
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### Prediction Result")
                st.metric("Purchase Probability", f"{result['purchase_probability']*100:.1f}%")
                
                risk_color = "green" if result['risk_level'] == "Low" else "orange" if result['risk_level'] == "Medium" else "red"
                st.markdown(f"**Customer Churn Risk Level:** <span style='color:{risk_color}; font-weight:bold; font-size:20px'>{result['risk_level']}</span>", unsafe_allow_html=True)
                
            with col2:
                st.markdown("### Explainability (SHAP)")
                if SHAP_AVAILABLE:
                    try:
                        # Extract components
                        model = st.session_state['predictor'].model
                        feature_names = st.session_state['predictor'].feature_names
                        processed_feats = result["processed_features"]
                        
                        # Convert dict to array in correct order
                        X_array = np.array([[processed_feats[f] for f in feature_names]])
                        
                        # Create Explainer
                        # Using TreeExplainer if RandomForest/XGBoost, otherwise Kernel/Linear Explainer
                        if hasattr(model, 'feature_importances_'):
                            explainer = shap.TreeExplainer(model)
                            shap_values = explainer.shap_values(X_array)
                            # SHAP returning shape depends on model. Random forest binary = list of len 2
                            if isinstance(shap_values, list):
                                sv = shap_values[1][0]
                                ev = explainer.expected_value[1]
                            else:
                                sv = shap_values[0]
                                ev = explainer.expected_value
                        else:
                            explainer = shap.Explainer(model, X_array)
                            shap_values = explainer(X_array)
                            sv = shap_values.values[0]
                            ev = shap_values.base_values[0]

                        # Ensure shap plots are sized cleanly for streamlit
                        fig, ax = plt.subplots(figsize=(6, 3))
                        shap.waterfall_plot(shap.Explanation(values=sv, base_values=ev, data=X_array[0], feature_names=feature_names), show=False)
                        st.pyplot(fig)
                        
                    except Exception as e:
                        st.warning(f"SHAP explanation generation failed for this model type: {e}")
                else:
                    st.warning("SHAP library is not installed.")

# Page: Business Insights
elif page == "💡 Business Insights":
    st.markdown('<h1 class="main-header">Automated Business Insights</h1>', unsafe_allow_html=True)
    if st.session_state['data'] is None:
        st.warning("Please upload or generate data first on the Home page.")
    else:
        with st.spinner("Analyzing dataset..."):
            ba = BusinessAnalysis(st.session_state['data'])
            insights = ba.generate_automated_insights()
            
        st.markdown("### Executive Summary")
        st.markdown(insights)
        
        st.markdown("---")
        st.markdown("### Deep Dive Queries")
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top 5 Products by Rating**")
            st.dataframe(ba.q3_top_products_by_rating(), hide_index=True)
            
            st.markdown("**Standard vs Express Shipping Revenue**")
            st.dataframe(ba.q4_standard_vs_express_shipping(), hide_index=True)
            
        with c2:
            st.markdown("**Products with highest discount attachment rates**")
            st.dataframe(ba.q6_discount_rates_by_product(), hide_index=True)
            
            st.markdown("**Revenue by Age Group**")
            st.dataframe(ba.q10_revenue_by_age_group(), hide_index=True)

# Page: API Documentation
elif page == "🔌 API Documentation":
    st.markdown('<h1 class="main-header">REST API Service</h1>', unsafe_allow_html=True)
    st.markdown("The platform exposes a FastAPI service containing endpoints for segmentation, model inference, and insights.")
    st.markdown("""
    ### Endpoints Available
    - `POST /predict_purchase`: Predicts purchase probability for a JSON payload representing a customer.
    - `GET /get_segments`: Returns hardcoded definitions or calculated clusters.
    - `GET /get_insights`: Generates business insights dynamically from the latest synthetic data source.
    """)
    st.info("The live API is available at: [https://customer-behavior-project.onrender.com/docs](https://customer-behavior-project.onrender.com/docs)")
