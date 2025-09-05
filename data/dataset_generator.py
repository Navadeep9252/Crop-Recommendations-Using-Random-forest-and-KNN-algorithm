import pandas as pd
import numpy as np
from sklearn.utils import shuffle

def generate_crop_dataset(n_samples=2000):
    """Generate a realistic crop recommendation dataset"""
    
    np.random.seed(42)  # For reproducibility
    
    # Define crop characteristics
    crop_profiles = {
        'Rice': {
            'temp_range': (20, 35),
            'rainfall_range': (1000, 2500),
            'humidity_range': (70, 90),
            'ph_range': (5.5, 7.0),
            'preferred_soil': ['Clay', 'Loamy'],
            'preferred_season': ['Monsoon', 'Summer']
        },
        'Wheat': {
            'temp_range': (10, 25),
            'rainfall_range': (300, 800),
            'humidity_range': (40, 70),
            'ph_range': (6.0, 7.5),
            'preferred_soil': ['Loamy', 'Clay'],
            'preferred_season': ['Winter', 'Spring']
        },
        'Corn': {
            'temp_range': (18, 30),
            'rainfall_range': (500, 1200),
            'humidity_range': (50, 80),
            'ph_range': (6.0, 7.0),
            'preferred_soil': ['Loamy', 'Sandy'],
            'preferred_season': ['Summer', 'Spring']
        },
        'Cotton': {
            'temp_range': (21, 35),
            'rainfall_range': (600, 1200),
            'humidity_range': (55, 85),
            'ph_range': (5.8, 8.0),
            'preferred_soil': ['Black', 'Loamy'],
            'preferred_season': ['Summer', 'Monsoon']
        },
        'Sugarcane': {
            'temp_range': (25, 35),
            'rainfall_range': (1200, 2000),
            'humidity_range': (70, 95),
            'ph_range': (6.0, 7.5),
            'preferred_soil': ['Loamy', 'Clay'],
            'preferred_season': ['Summer', 'Monsoon']
        },
        'Soybean': {
            'temp_range': (20, 30),
            'rainfall_range': (450, 900),
            'humidity_range': (60, 80),
            'ph_range': (6.0, 7.0),
            'preferred_soil': ['Loamy', 'Sandy'],
            'preferred_season': ['Summer', 'Monsoon']
        },
        'Potato': {
            'temp_range': (15, 25),
            'rainfall_range': (400, 800),
            'humidity_range': (70, 85),
            'ph_range': (5.0, 6.5),
            'preferred_soil': ['Sandy', 'Loamy'],
            'preferred_season': ['Winter', 'Spring']
        },
        'Tomato': {
            'temp_range': (18, 28),
            'rainfall_range': (600, 1000),
            'humidity_range': (65, 85),
            'ph_range': (6.0, 7.0),
            'preferred_soil': ['Loamy', 'Sandy'],
            'preferred_season': ['Spring', 'Autumn']
        }
    }
    
    # All possible values
    all_soil_types = ['Clay', 'Sandy', 'Loamy', 'Black', 'Red']
    all_seasons = ['Spring', 'Summer', 'Monsoon', 'Autumn', 'Winter']
    
    # Generate dataset
    data = []
    
    samples_per_crop = n_samples // len(crop_profiles)
    
    for crop, profile in crop_profiles.items():
        for _ in range(samples_per_crop):
            # Generate ideal conditions (80% of samples)
            if np.random.random() < 0.8:
                temp = np.random.uniform(*profile['temp_range'])
                rainfall = np.random.uniform(*profile['rainfall_range'])
                humidity = np.random.uniform(*profile['humidity_range'])
                ph = np.random.uniform(*profile['ph_range'])
                soil = np.random.choice(profile['preferred_soil'])
                season = np.random.choice(profile['preferred_season'])
            else:
                # Generate some non-ideal conditions for variability
                temp = np.random.uniform(5, 45)
                rainfall = np.random.uniform(200, 3000)
                humidity = np.random.uniform(30, 95)
                ph = np.random.uniform(4.5, 8.5)
                soil = np.random.choice(all_soil_types)
                season = np.random.choice(all_seasons)
            
            # Add some noise to make it more realistic
            temp += np.random.normal(0, 1)
            rainfall += np.random.normal(0, 50)
            humidity += np.random.normal(0, 3)
            ph += np.random.normal(0, 0.2)
            
            # Ensure values are within reasonable bounds
            temp = np.clip(temp, 5, 45)
            rainfall = np.clip(rainfall, 100, 3000)
            humidity = np.clip(humidity, 20, 100)
            ph = np.clip(ph, 4.0, 9.0)
            
            data.append({
                'Temperature': round(temp, 1),
                'Rainfall': round(rainfall, 1),
                'Humidity': round(humidity, 1),
                'pH': round(ph, 2),
                'Soil_Type': soil,
                'Season': season,
                'Crop': crop
            })
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(data)
    df = shuffle(df, random_state=42)
    df = df.reset_index(drop=True)
    
    # Add some additional samples for edge cases
    edge_cases = []
    for _ in range(200):
        crop = np.random.choice(list(crop_profiles.keys()))
        profile = crop_profiles[crop]
        
        # Create borderline conditions
        temp = np.random.choice([profile['temp_range'][0] - 2, profile['temp_range'][1] + 2])
        rainfall = np.random.choice([profile['rainfall_range'][0] - 100, profile['rainfall_range'][1] + 100])
        humidity = np.random.uniform(30, 95)
        ph = np.random.uniform(4.5, 8.5)
        soil = np.random.choice(all_soil_types)
        season = np.random.choice(all_seasons)
        
        temp = np.clip(temp, 5, 45)
        rainfall = np.clip(rainfall, 100, 3000)
        
        edge_cases.append({
            'Temperature': round(temp, 1),
            'Rainfall': round(rainfall, 1),
            'Humidity': round(humidity, 1),
            'pH': round(ph, 2),
            'Soil_Type': soil,
            'Season': season,
            'Crop': crop
        })
    
    edge_df = pd.DataFrame(edge_cases)
    df = pd.concat([df, edge_df], ignore_index=True)
    df = shuffle(df, random_state=42)
    df = df.reset_index(drop=True)
    
    return df

def save_dataset(df, filename='crop_dataset.csv'):
    """Save the generated dataset to a CSV file"""
    df.to_csv(filename, index=False)
    print(f"Dataset saved to {filename}")
    print(f"Dataset shape: {df.shape}")
    print(f"Crops: {df['Crop'].unique()}")
    print(f"Crop distribution:\n{df['Crop'].value_counts()}")

if __name__ == "__main__":
    # Generate and save dataset
    df = generate_crop_dataset()
    save_dataset(df)
    
    # Display basic statistics
    print("\nDataset Statistics:")
    print(df.describe())
    
    print("\nCategorical Variables:")
    print(f"Soil Types: {df['Soil_Type'].unique()}")
    print(f"Seasons: {df['Season'].unique()}")