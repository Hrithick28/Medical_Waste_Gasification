"""
Example script demonstrating how to load the Random Forest surrogate model
and generate syngas predictions for any gasification operational point.
Used as the inference core for the Digital Twin.
"""

import os
import joblib
import numpy as np
import pandas as pd

# Load model bundle
model_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(model_dir, 'rf_surrogate_model.joblib')
bundle = joblib.load(model_path)

models = bundle['models']
feature_names = bundle['feature_names']
target_names = bundle['target_names']

def predict_syngas(temperature_c, feed_id, reactor_type, er=None, steam_to_feed=None):
    """
    Predicts syngas composition and LHV using the Random Forest surrogate model.
    
    Parameters:
    -----------
    temperature_c : float
        Gasification temperature in °C (e.g. 1000.0)
    feed_id : str
        'Feed_A' (MW-S1 high energy) or 'Feed_B' (MW-S3 oxygen-rich)
    reactor_type : str
        'Plasma' or 'Fluidized_Bed'
    er : float or None
        Equivalence ratio (used for Plasma; set to None or ignored for Fluidized_Bed)
    steam_to_feed : float or None
        Steam to feed mass ratio (used for Fluidized_Bed; set to None or ignored for Plasma)
        
    Returns:
    --------
    dict containing predicted H2_pct, CO_pct, CO2_pct, CH4_pct, Syngas_LHV, and input echo.
    """
    # Feature encoding
    if reactor_type == 'Plasma':
        has_er = 1
        er_val = float(er) if er is not None else 0.25
        has_steam = 0
        steam_val = 0.0
        rf_fb = 0
        rf_plasma = 1
    elif reactor_type == 'Fluidized_Bed':
        has_er = 0
        er_val = 0.0
        has_steam = 1
        steam_val = float(steam_to_feed) if steam_to_feed is not None else 1.33
        rf_fb = 1
        rf_plasma = 0
    else:
        raise ValueError(f"Unknown reactor_type: {reactor_type}. Use 'Plasma' or 'Fluidized_Bed'.")
        
    feed_a = 1 if feed_id == 'Feed_A' else 0
    feed_b = 1 if feed_id == 'Feed_B' else 0
    
    # Feature vector matching bundle['feature_names']:
    # ['Temperature_C', 'Has_ER', 'ER', 'Has_Steam', 'Steam_to_Feed',
    #  'Reactor_Fluidized_Bed', 'Reactor_Plasma', 'Feed_Feed_A', 'Feed_Feed_B']
    feat_vector = np.array([[
        float(temperature_c),
        has_er,
        er_val,
        has_steam,
        steam_val,
        rf_fb,
        rf_plasma,
        feed_a,
        feed_b
    ]])
    
    predictions = {}
    for tgt in target_names:
        pred_val = models[tgt].predict(feat_vector)[0]
        predictions[tgt] = round(float(pred_val), 3)
        
    return {
        'Inputs': {
            'Temperature_C': temperature_c,
            'Feed_ID': feed_id,
            'Reactor_Type': reactor_type,
            'ER': er_val if has_er == 1 else 'NR (N/A)',
            'Steam_to_Feed': steam_val if has_steam == 1 else 'NR (N/A)'
        },
        'Predictions': predictions
    }

if __name__ == '__main__':
    print("=" * 65)
    print("SURROGATE MODEL PREDICTION EXAMPLES")
    print("=" * 65)
    
    # Example 1: Plasma Gasification Base Case (Feed A, 1000°C, ER=0.25)
    res1 = predict_syngas(temperature_c=1000.0, feed_id='Feed_A', reactor_type='Plasma', er=0.25)
    print("\n[Example 1] Plasma Gasification:")
    print("Inputs     :", res1['Inputs'])
    print("Predictions:", res1['Predictions'])
    
    # Example 2: Fluidized Bed Gasification (Feed B, 1050°C, Steam/Feed=1.33)
    res2 = predict_syngas(temperature_c=1050.0, feed_id='Feed_B', reactor_type='Fluidized_Bed', steam_to_feed=1.33)
    print("\n[Example 2] Fluidized Bed Gasification:")
    print("Inputs     :", res2['Inputs'])
    print("Predictions:", res2['Predictions'])
    print("=" * 65)
