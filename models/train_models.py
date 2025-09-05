import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def prepare_data(df):
    """Prepare data for training by encoding categorical variables"""
    # Create a copy to avoid modifying original data
    data = df.copy()
    
    # Initialize encoders
    label_encoders = {}
    
    # Encode categorical features
    categorical_features = ['Soil_Type', 'Season']
    for feature in categorical_features:
        le = LabelEncoder()
        data[f'{feature}_encoded'] = le.fit_transform(data[feature])
        label_encoders[feature] = le
    
    # Prepare features and target
    feature_columns = ['Temperature', 'Rainfall', 'Humidity', 'pH', 'Soil_Type_encoded', 'Season_encoded']
    X = data[feature_columns]
    y = data['Crop']
    
    # Encode target variable
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)
    
    return X, y_encoded, label_encoders, target_encoder

def train_and_save_models(df):
    """Train Random Forest and KNN models and save them"""
    # Create models directory if it doesn't exist
    if not os.path.exists('saved_models'):
        os.makedirs('saved_models')
    
    # Prepare data
    X, y, label_encoders, target_encoder = prepare_data(df)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features for KNN
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("Training Random Forest model...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    # Train KNN
    print("Training KNN model...")
    knn_model = KNeighborsClassifier(
        n_neighbors=7,
        weights='distance',
        metric='euclidean'
    )
    knn_model.fit(X_train_scaled, y_train)
    
    # Evaluate models
    rf_pred = rf_model.predict(X_test)
    knn_pred = knn_model.predict(X_test_scaled)
    
    rf_accuracy = accuracy_score(y_test, rf_pred)
    knn_accuracy = accuracy_score(y_test, knn_pred)
    
    print(f"Random Forest Accuracy: {rf_accuracy:.3f}")
    print(f"KNN Accuracy: {knn_accuracy:.3f}")
    
    # Save models
    with open('saved_models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    
    with open('saved_models/knn_model.pkl', 'wb') as f:
        pickle.dump(knn_model, f)
    
    with open('saved_models/label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    
    with open('saved_models/target_encoder.pkl', 'wb') as f:
        pickle.dump(target_encoder, f)
    
    with open('saved_models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save feature importance for Random Forest
    feature_names = ['Temperature', 'Rainfall', 'Humidity', 'pH', 'Soil_Type', 'Season']
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    feature_importance.to_csv('saved_models/feature_importance.csv', index=False)
    
    print("Models saved successfully!")
    print("\nFeature Importance (Random Forest):")
    print(feature_importance)
    
    return rf_model, knn_model, label_encoders, target_encoder, scaler

if __name__ == "__main__":
    from data.dataset_generator import generate_crop_dataset
    
    # Generate dataset and train models
    df = generate_crop_dataset()
    train_and_save_models(df)