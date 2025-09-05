import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_models():
    """Load trained models and encoders"""
    try:
        with open('saved_models/random_forest_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        
        with open('saved_models/knn_model.pkl', 'rb') as f:
            knn_model = pickle.load(f)
        
        with open('saved_models/label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
        
        with open('saved_models/target_encoder.pkl', 'rb') as f:
            target_encoder = pickle.load(f)
        
        with open('saved_models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        return rf_model, knn_model, label_encoders, target_encoder, scaler
    
    except FileNotFoundError as e:
        raise FileNotFoundError("Model files not found. Please train the models first.")

def prepare_input_data(input_df, label_encoders):
    """Prepare input data for prediction"""
    # Create a copy to avoid modifying original data
    data = input_df.copy()
    
    # Encode categorical features
    for feature in ['Soil_Type', 'Season']:
        if feature in data.columns:
            data[f'{feature}_encoded'] = label_encoders[feature].transform(data[feature])
    
    # Select features in the correct order
    feature_columns = ['Temperature', 'Rainfall', 'Humidity', 'pH', 'Soil_Type_encoded', 'Season_encoded']
    return data[feature_columns]

def predict_crop(model, input_data, label_encoders, target_encoder, scaler, model_type='random_forest'):
    """Make crop prediction using the specified model"""
    try:
        # Prepare input data
        X = prepare_input_data(input_data, label_encoders)
        
        # Scale data for KNN
        if model_type == 'knn':
            X = scaler.transform(X)
        
        # Make prediction
        prediction = model.predict(X)[0]
        prediction_proba = model.predict_proba(X)[0]
        
        # Get crop name
        crop_name = target_encoder.inverse_transform([prediction])[0]
        
        # Get confidence (max probability)
        confidence = np.max(prediction_proba)
        
        return crop_name, confidence
    
    except Exception as e:
        return f"Error: {str(e)}", 0.0

def get_feature_importance():
    """Get feature importance from Random Forest model"""
    try:
        feature_importance = pd.read_csv('saved_models/feature_importance.csv')
        return feature_importance
    except FileNotFoundError:
        return None

def get_all_predictions(input_data, label_encoders, target_encoder, scaler, rf_model, knn_model):
    """Get predictions from both models with probabilities"""
    try:
        # Prepare input data
        X = prepare_input_data(input_data, label_encoders)
        
        # Random Forest predictions
        rf_prediction = rf_model.predict(X)[0]
        rf_proba = rf_model.predict_proba(X)[0]
        rf_crop = target_encoder.inverse_transform([rf_prediction])[0]
        rf_confidence = np.max(rf_proba)
        
        # KNN predictions
        X_scaled = scaler.transform(X)
        knn_prediction = knn_model.predict(X_scaled)[0]
        knn_proba = knn_model.predict_proba(X_scaled)[0]
        knn_crop = target_encoder.inverse_transform([knn_prediction])[0]
        knn_confidence = np.max(knn_proba)
        
        # Get all class probabilities
        classes = target_encoder.classes_
        rf_all_proba = dict(zip(classes, rf_proba))
        knn_all_proba = dict(zip(classes, knn_proba))
        
        return {
            'rf_prediction': rf_crop,
            'rf_confidence': rf_confidence,
            'rf_probabilities': rf_all_proba,
            'knn_prediction': knn_crop,
            'knn_confidence': knn_confidence,
            'knn_probabilities': knn_all_proba
        }
    
    except Exception as e:
        return {'error': str(e)}