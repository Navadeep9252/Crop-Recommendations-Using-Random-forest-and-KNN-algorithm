import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import os
from models.train_models import train_and_save_models
from models.model_utils import load_models, predict_crop
from utils.validation import validate_inputs
from data.dataset_generator import generate_crop_dataset

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_or_train_models():
    """Load existing models or train new ones if they don't exist"""
    try:
        rf_model, knn_model, label_encoders, target_encoder, scaler = load_models()
        return rf_model, knn_model, label_encoders, target_encoder, scaler
    except FileNotFoundError:
        st.info("Training models for the first time. This may take a moment...")
        with st.spinner("Training Random Forest and KNN models..."):
            # Generate dataset and train models
            df = generate_crop_dataset()
            train_and_save_models(df)
            rf_model, knn_model, label_encoders, target_encoder, scaler = load_models()
        st.success("Models trained and saved successfully!")
        return rf_model, knn_model, label_encoders, target_encoder, scaler

def main():
    # Load models
    rf_model, knn_model, label_encoders, target_encoder, scaler = load_or_train_models()
    
    # Main title and description
    st.title("🌾 Crop Recommendation System")
    st.markdown("""
    This intelligent system uses **Random Forest** and **K-Nearest Neighbors (KNN)** algorithms 
    to recommend the best crops based on environmental conditions and soil characteristics.
    """)
    
    # Sidebar for inputs
    st.sidebar.header("🌱 Input Parameters")
    st.sidebar.markdown("Enter the environmental and soil conditions:")
    
    # Input fields
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            value=25.0,
            step=0.1,
            help="Average temperature in Celsius"
        )
        
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=3000.0,
            value=800.0,
            step=10.0,
            help="Annual rainfall in millimeters"
        )
    
    with col2:
        soil_type = st.selectbox(
            "Soil Type",
            options=["Clay", "Sandy", "Loamy", "Black", "Red"],
            index=2,
            help="Select the predominant soil type"
        )
        
        season = st.selectbox(
            "Season",
            options=["Spring", "Summer", "Monsoon", "Autumn", "Winter"],
            index=1,
            help="Select the current season"
        )
    
    # Additional parameters
    st.sidebar.subheader("Advanced Parameters")
    humidity = st.sidebar.slider("Humidity (%)", 0, 100, 65, help="Relative humidity percentage")
    ph_level = st.sidebar.slider("Soil pH", 4.0, 9.0, 6.5, 0.1, help="Soil pH level")
    
    # Predict button
    predict_button = st.sidebar.button("🔍 Get Crop Recommendations", type="primary")
    
    # Main content area
    if predict_button:
        # Validate inputs
        validation_result = validate_inputs(temperature, rainfall, humidity, ph_level)
        
        if not validation_result["valid"]:
            st.error("❌ " + validation_result["message"])
            return
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'Temperature': [temperature],
            'Rainfall': [rainfall],
            'Humidity': [humidity],
            'pH': [ph_level],
            'Soil_Type': [soil_type],
            'Season': [season]
        })
        
        # Get predictions
        with st.spinner("Analyzing conditions and generating recommendations..."):
            rf_prediction, rf_confidence = predict_crop(rf_model, input_data, label_encoders, target_encoder, scaler, 'random_forest')
            knn_prediction, knn_confidence = predict_crop(knn_model, input_data, label_encoders, target_encoder, scaler, 'knn')
        
        # Display results
        st.header("📊 Crop Recommendations")
        
        # Create two columns for model comparisons
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🌳 Random Forest Model")
            st.metric(
                label="Recommended Crop",
                value=rf_prediction,
                help="Crop recommended by Random Forest algorithm"
            )
            
            # Confidence bar
            confidence_color = "green" if rf_confidence > 0.8 else "orange" if rf_confidence > 0.6 else "red"
            st.markdown(f"""
            <div style="background-color: {confidence_color}; width: {rf_confidence*100}%; height: 20px; border-radius: 10px; margin: 10px 0;">
                <div style="text-align: center; line-height: 20px; color: white; font-weight: bold;">
                    {rf_confidence:.1%} Confidence
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.subheader("🎯 K-Nearest Neighbors Model")
            st.metric(
                label="Recommended Crop",
                value=knn_prediction,
                help="Crop recommended by KNN algorithm"
            )
            
            # Confidence bar
            confidence_color = "green" if knn_confidence > 0.8 else "orange" if knn_confidence > 0.6 else "red"
            st.markdown(f"""
            <div style="background-color: {confidence_color}; width: {knn_confidence*100}%; height: 20px; border-radius: 10px; margin: 10px 0;">
                <div style="text-align: center; line-height: 20px; color: white; font-weight: bold;">
                    {knn_confidence:.1%} Confidence
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Consensus recommendation
        st.subheader("🎯 Final Recommendation")
        if rf_prediction == knn_prediction:
            st.success(f"✅ **Both models agree**: {rf_prediction} is the best crop for these conditions!")
            consensus_confidence = (rf_confidence + knn_confidence) / 2
            st.info(f"Average confidence: {consensus_confidence:.1%}")
        else:
            st.warning(f"⚠️ **Models disagree**: Random Forest suggests {rf_prediction}, while KNN suggests {knn_prediction}")
            if rf_confidence > knn_confidence:
                st.info(f"💡 **Recommendation**: Consider {rf_prediction} (higher confidence: {rf_confidence:.1%})")
            else:
                st.info(f"💡 **Recommendation**: Consider {knn_prediction} (higher confidence: {knn_confidence:.1%})")
        
        # Environmental analysis
        st.subheader("🌍 Environmental Analysis")
        
        # Create visualization of input parameters
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Temperature Analysis', 'Rainfall Analysis', 'Humidity Analysis', 'pH Analysis'),
            specs=[[{"type": "indicator"}, {"type": "indicator"}],
                   [{"type": "indicator"}, {"type": "indicator"}]]
        )
        
        # Temperature gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=temperature,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "°C"},
            gauge={'axis': {'range': [None, 50]},
                   'bar': {'color': "darkblue"},
                   'steps': [{'range': [0, 15], 'color': "lightgray"},
                            {'range': [15, 35], 'color': "gray"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 40}}),
            row=1, col=1)
        
        # Rainfall gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=rainfall,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "mm"},
            gauge={'axis': {'range': [None, 3000]},
                   'bar': {'color': "darkgreen"},
                   'steps': [{'range': [0, 1000], 'color': "lightgray"},
                            {'range': [1000, 2000], 'color': "gray"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 2500}}),
            row=1, col=2)
        
        # Humidity gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=humidity,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "%"},
            gauge={'axis': {'range': [None, 100]},
                   'bar': {'color': "orange"},
                   'steps': [{'range': [0, 40], 'color': "lightgray"},
                            {'range': [40, 80], 'color': "gray"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 90}}),
            row=2, col=1)
        
        # pH gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=ph_level,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "pH"},
            gauge={'axis': {'range': [4, 9]},
                   'bar': {'color': "purple"},
                   'steps': [{'range': [4, 6], 'color': "lightgray"},
                            {'range': [6, 8], 'color': "gray"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 8.5}}),
            row=2, col=2)
        
        fig.update_layout(height=400, showlegend=False, title_text="Input Parameters Analysis")
        st.plotly_chart(fig, use_container_width=True)
        
        # Additional information
        st.subheader("ℹ️ Crop Information")
        crop_info = {
            "Rice": "🌾 Requires high water availability and warm temperatures. Best in clayey soil.",
            "Wheat": "🌾 Cold-tolerant crop, requires moderate rainfall. Thrives in loamy soil.",
            "Corn": "🌽 Heat-loving crop with moderate water needs. Prefers well-drained soil.",
            "Cotton": "🤍 Requires hot weather and moderate rainfall. Best in black cotton soil.",
            "Sugarcane": "🎋 High water requirement crop. Thrives in tropical conditions.",
            "Soybean": "🫘 Versatile crop with moderate climate needs. Good in various soil types.",
            "Potato": "🥔 Cool weather crop with moderate water needs. Prefers sandy loam.",
            "Tomato": "🍅 Requires warm temperatures and consistent moisture. Good in loamy soil."
        }
        
        if rf_prediction in crop_info:
            st.info(crop_info[rf_prediction])
        if knn_prediction in crop_info and knn_prediction != rf_prediction:
            st.info(crop_info[knn_prediction])
    
    else:
        # Default page content
        st.header("🚀 How to Use")
        st.markdown("""
        1. **Enter Environmental Data**: Use the sidebar to input temperature, rainfall, humidity, and soil pH
        2. **Select Soil and Season**: Choose your soil type and current season
        3. **Get Recommendations**: Click the "Get Crop Recommendations" button
        4. **Compare Results**: View predictions from both Random Forest and KNN algorithms
        5. **Make Informed Decisions**: Use the consensus recommendation and confidence scores
        """)
        
        st.header("🧠 About the Models")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Random Forest")
            st.markdown("""
            - **Ensemble Learning**: Uses multiple decision trees
            - **High Accuracy**: Excellent for complex patterns
            - **Feature Importance**: Shows which factors matter most
            - **Robust**: Handles noise and outliers well
            """)
        
        with col2:
            st.subheader("K-Nearest Neighbors")
            st.markdown("""
            - **Instance-Based**: Uses similar historical cases
            - **Simple & Intuitive**: Easy to understand predictions
            - **Local Patterns**: Good for region-specific recommendations
            - **No Training**: Makes predictions based on neighbors
            """)

if __name__ == "__main__":
    main()