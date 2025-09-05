import pandas as pd
import numpy as np

def validate_inputs(temperature, rainfall, humidity, ph_level):
    """
    Validate user inputs for crop recommendation
    
    Args:
        temperature (float): Temperature in Celsius
        rainfall (float): Rainfall in mm
        humidity (float): Humidity percentage
        ph_level (float): Soil pH level
    
    Returns:
        dict: Validation result with 'valid' boolean and 'message' string
    """
    
    errors = []
    warnings = []
    
    # Temperature validation
    if temperature < -10 or temperature > 50:
        errors.append("Temperature must be between -10°C and 50°C")
    elif temperature < 5 or temperature > 45:
        warnings.append("Temperature is outside the optimal range for most crops (5-45°C)")
    
    # Rainfall validation
    if rainfall < 0 or rainfall > 5000:
        errors.append("Rainfall must be between 0mm and 5000mm")
    elif rainfall < 200 or rainfall > 3000:
        warnings.append("Rainfall is outside the typical range for most crops (200-3000mm)")
    
    # Humidity validation
    if humidity < 0 or humidity > 100:
        errors.append("Humidity must be between 0% and 100%")
    elif humidity < 30 or humidity > 95:
        warnings.append("Humidity is outside the optimal range for most crops (30-95%)")
    
    # pH validation
    if ph_level < 3.0 or ph_level > 10.0:
        errors.append("Soil pH must be between 3.0 and 10.0")
    elif ph_level < 5.0 or ph_level > 8.5:
        warnings.append("Soil pH is outside the optimal range for most crops (5.0-8.5)")
    
    # Logical validations
    if temperature > 35 and humidity > 90:
        warnings.append("Very high temperature with very high humidity may indicate extreme conditions")
    
    if rainfall > 2000 and humidity < 50:
        warnings.append("High rainfall with low humidity seems inconsistent")
    
    if temperature < 10 and rainfall > 2000:
        warnings.append("Cold temperature with very high rainfall may limit crop options")
    
    # Determine validation result
    if errors:
        return {
            'valid': False,
            'message': "Validation errors: " + "; ".join(errors)
        }
    
    if warnings:
        warning_message = "Warnings: " + "; ".join(warnings)
        return {
            'valid': True,
            'message': warning_message,
            'warnings': warnings
        }
    
    return {
        'valid': True,
        'message': "All inputs are valid",
        'warnings': []
    }

def validate_soil_type(soil_type):
    """Validate soil type input"""
    valid_soil_types = ['Clay', 'Sandy', 'Loamy', 'Black', 'Red']
    
    if soil_type not in valid_soil_types:
        return {
            'valid': False,
            'message': f"Invalid soil type. Must be one of: {', '.join(valid_soil_types)}"
        }
    
    return {'valid': True, 'message': "Valid soil type"}

def validate_season(season):
    """Validate season input"""
    valid_seasons = ['Spring', 'Summer', 'Monsoon', 'Autumn', 'Winter']
    
    if season not in valid_seasons:
        return {
            'valid': False,
            'message': f"Invalid season. Must be one of: {', '.join(valid_seasons)}"
        }
    
    return {'valid': True, 'message': "Valid season"}

def get_input_recommendations(temperature, rainfall, humidity, ph_level, soil_type, season):
    """
    Provide recommendations for improving input conditions
    
    Returns:
        dict: Recommendations for better crop growing conditions
    """
    
    recommendations = []
    
    # Temperature recommendations
    if temperature < 15:
        recommendations.append("Consider greenhouse cultivation or wait for warmer weather")
    elif temperature > 35:
        recommendations.append("Provide shade or cooling systems to protect crops from extreme heat")
    
    # Rainfall recommendations
    if rainfall < 400:
        recommendations.append("Consider irrigation systems to supplement low rainfall")
    elif rainfall > 2000:
        recommendations.append("Ensure proper drainage to prevent waterlogging")
    
    # Humidity recommendations
    if humidity < 40:
        recommendations.append("Consider misting systems or mulching to increase humidity")
    elif humidity > 85:
        recommendations.append("Improve air circulation to reduce fungal disease risk")
    
    # pH recommendations
    if ph_level < 6.0:
        recommendations.append("Consider adding lime to increase soil pH")
    elif ph_level > 7.5:
        recommendations.append("Consider adding organic matter or sulfur to decrease soil pH")
    
    # Soil type recommendations
    soil_recommendations = {
        'Sandy': "Sandy soil drains well but may need more frequent watering and fertilization",
        'Clay': "Clay soil retains water well but may need improved drainage",
        'Black': "Black soil is very fertile and good for cotton and other crops",
        'Red': "Red soil is good for some crops but may need pH adjustment",
        'Loamy': "Loamy soil is ideal for most crops with good drainage and fertility"
    }
    
    if soil_type in soil_recommendations:
        recommendations.append(soil_recommendations[soil_type])
    
    # Season recommendations
    season_recommendations = {
        'Spring': "Good time for planting many crops as temperatures rise",
        'Summer': "Hot season - choose heat-tolerant crops and ensure adequate water",
        'Monsoon': "High rainfall season - good for water-loving crops, watch for diseases",
        'Autumn': "Cooling temperatures - good for cool-season crops",
        'Winter': "Cold season - limited to cold-tolerant crops or protected cultivation"
    }
    
    if season in season_recommendations:
        recommendations.append(season_recommendations[season])
    
    return {
        'recommendations': recommendations,
        'total_recommendations': len(recommendations)
    }

def check_extreme_conditions(temperature, rainfall, humidity, ph_level):
    """
    Check for extreme weather conditions that might affect crop growth
    
    Returns:
        dict: Information about extreme conditions
    """
    
    extreme_conditions = []
    severity_level = "normal"
    
    # Check for extreme temperature
    if temperature < 5:
        extreme_conditions.append("Extremely cold conditions - risk of frost damage")
        severity_level = "high"
    elif temperature > 40:
        extreme_conditions.append("Extremely hot conditions - risk of heat stress")
        severity_level = "high"
    
    # Check for extreme rainfall
    if rainfall < 200:
        extreme_conditions.append("Very low rainfall - drought conditions")
        if severity_level != "high":
            severity_level = "medium"
    elif rainfall > 2500:
        extreme_conditions.append("Very high rainfall - flood risk")
        severity_level = "high"
    
    # Check for extreme humidity
    if humidity < 30:
        extreme_conditions.append("Very low humidity - increased water stress")
        if severity_level == "normal":
            severity_level = "medium"
    elif humidity > 90:
        extreme_conditions.append("Very high humidity - increased disease risk")
        if severity_level != "high":
            severity_level = "medium"
    
    # Check for extreme pH
    if ph_level < 5.0:
        extreme_conditions.append("Very acidic soil - may limit nutrient availability")
        if severity_level == "normal":
            severity_level = "medium"
    elif ph_level > 8.0:
        extreme_conditions.append("Very alkaline soil - may limit nutrient availability")
        if severity_level == "normal":
            severity_level = "medium"
    
    return {
        'extreme_conditions': extreme_conditions,
        'severity_level': severity_level,
        'has_extreme_conditions': len(extreme_conditions) > 0
    }