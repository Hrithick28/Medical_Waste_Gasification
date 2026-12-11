"""
================================================================================
MEDICAL WASTE GASIFICATION DIGITAL TWIN (v2 — UNCERTAINTY-ENABLED)
================================================================================
Stage 6: Digital Twin Predictive Core with Ensemble Tree Spread & Domain Validation.
Loads the verified Random Forest surrogate model v2 (03_ML\\model\\rf_surrogate_model_v2.joblib)
and performs operational prediction with tree-level uncertainty quantification:
  - Point prediction (ensemble mean)
  - Ensemble standard deviation (std)
  - 10th percentile (P10) & 90th percentile (P90) prediction intervals

Supports all 5 verified feedstocks:
  - Feed_MW-S1 (P01 Sample 1: Plastic-rich polyolefin) [alias: 'Feed_A']
  - Feed_MW-S2 (P01 Sample 2: Mixed plastic/rubber)
  - Feed_MW-S3 (P01 Sample 3: Cellulosic gauze) [alias: 'Feed_B']
  - Feed_MW-S4 (P02 CPMW: Chemical-pharmaceutical waste, 30% inert Si)
  - Feed_MW-S5 (P03 Consumables Blend)
================================================================================
"""

import os
import sys
import types
import numpy as np

# Pyarrow DLL safety mock for Windows environment
if 'pyarrow' not in sys.modules:
    pa = types.ModuleType('pyarrow')
    pa.__version__ = '0.0.0'
    class DummyPyarrow:
        pass
    pa.Table = pa.RecordBatch = pa.Array = pa.ChunkedArray = DummyPyarrow
    sys.modules['pyarrow'] = pa

import joblib

# Resolve paths to ML model v2
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))

model_v2_path = os.path.join(project_root, '03_ML', 'model', 'rf_surrogate_model_v2.joblib')
if not os.path.exists(model_v2_path):
    # Fallback to local dashboard model or v1 if needed
    model_v2_path = os.path.join(current_dir, 'model', 'rf_surrogate_model_v2.joblib')
    if not os.path.exists(model_v2_path):
        model_v2_path = os.path.join(project_root, '03_ML', 'model', 'rf_surrogate_model.joblib')

if not os.path.exists(model_v2_path):
    raise FileNotFoundError(f"Model file not found at: {model_v2_path}")

_BUNDLE = joblib.load(model_v2_path)
_MODELS = _BUNDLE['models']
_FEATURE_NAMES = _BUNDLE['feature_names']
_TARGET_NAMES = _BUNDLE['target_names']
_FEED_LIST = _BUNDLE.get('feed_list', ['Feed_MW-S1', 'Feed_MW-S2', 'Feed_MW-S3', 'Feed_MW-S4', 'Feed_MW-S5'])

# Canonical Feed mapping dictionary
FEED_ALIASES = {
    'Feed_A': 'Feed_MW-S1',
    'Feed_B': 'Feed_MW-S3',
    'MW-S1': 'Feed_MW-S1',
    'MW-S2': 'Feed_MW-S2',
    'MW-S3': 'Feed_MW-S3',
    'MW-S4': 'Feed_MW-S4',
    'MW-S5': 'Feed_MW-S5',
    'Feed_MW-S1': 'Feed_MW-S1',
    'Feed_MW-S2': 'Feed_MW-S2',
    'Feed_MW-S3': 'Feed_MW-S3',
    'Feed_MW-S4': 'Feed_MW-S4',
    'Feed_MW-S5': 'Feed_MW-S5',
}


def run_digital_twin(feed_id: str, reactor_type: str, temperature_c: float,
                     er: float = None, steam_to_feed: float = None) -> dict:
    """
    Executes Digital Twin prediction with strict domain verification and
    Random Forest ensemble tree spread (uncertainty bounds).

    Parameters:
    -----------
    feed_id : str
        Feed identifier: 'Feed_MW-S1' through 'Feed_MW-S5' (or aliases 'Feed_A', 'Feed_B')
    reactor_type : str
        'Plasma' or 'Fluidized_Bed'
    temperature_c : float
        Operating reactor temperature in °C
    er : float, optional
        Equivalence ratio (0.15 - 0.35, Plasma only)
    steam_to_feed : float, optional
        Steam-to-feed mass ratio (1.33, Fluidized Bed only)

    Returns:
    --------
    dict with:
      - 'status': 'VALID', 'EXTRAPOLATION_WARNING', or 'INVALID_REGIME'
      - 'in_domain': bool
      - 'warnings': list of str
      - 'inputs': dict of parsed inputs
      - 'predictions': dict of predicted point values (mean)
      - 'uncertainty': dict with 'std', 'p10', 'p90' for each target
    """
    # 1. Standardize Feed ID
    if feed_id not in FEED_ALIASES:
        raise ValueError(f"Invalid feed_id '{feed_id}'. Must be one of: {list(FEED_ALIASES.keys())}")
    canonical_feed = FEED_ALIASES[feed_id]

    if reactor_type not in ['Plasma', 'Fluidized_Bed']:
        raise ValueError(f"Invalid reactor_type '{reactor_type}'. Must be 'Plasma' or 'Fluidized_Bed'.")

    temperature_c = float(temperature_c)
    warnings = []
    in_domain = True
    status = 'VALID'

    # 2. Reactor Domain Verification
    if reactor_type == 'Plasma':
        if steam_to_feed is not None:
            warnings.append("Note: 'steam_to_feed' is not applicable to Plasma gasification and was ignored.")
        
        if er is None:
            er = 0.25  # default
        er = float(er)

        # Domain Check: Plasma
        if temperature_c < 500.0:
            status = 'INVALID_REGIME'
            in_domain = False
            warnings.append(
                f"CRITICAL ERROR / INVALID REGIME: Temperature {temperature_c:.1f}°C is below 500°C. "
                "Per literature validation VAL-07 (P03, ~350°C), thermal equilibrium cannot predict "
                "non-thermal plasma dissociation chemistry (which yields >60% H2, vs <0.5% predicted). "
                "This surrogate model CANNOT be used in this low-temperature plasma regime."
            )
        elif temperature_c < 700.0 or temperature_c > 1200.0:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"IN_DOMAIN=False: Temperature {temperature_c:.1f}°C is outside the verified training domain [700°C, 1200°C]. "
                "Predictions represent numerical extrapolation and carry high uncertainty."
            )

        if er < 0.15 or er > 0.35:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"IN_DOMAIN=False: ER {er:.2f} is outside the simulated training domain [0.15, 0.35]. "
                "Predictions represent extrapolation beyond tested stoichiometry."
            )

        has_er = 1
        er_val = er
        has_steam = 0
        steam_val = 0.0
        rf_fb = 0
        rf_plasma = 1

    else:  # Fluidized_Bed
        if er is not None:
            warnings.append("Note: 'er' is not applicable to steam/converter-gas Fluidized Bed gasification and was ignored.")
        
        if steam_to_feed is None:
            steam_to_feed = 1.33
        steam_to_feed = float(steam_to_feed)

        # Domain Check: Fluidized Bed
        if temperature_c < 900.0 or temperature_c > 1125.0:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"IN_DOMAIN=False: Temperature {temperature_c:.1f}°C is outside the simulated training domain [900°C, 1125°C]. "
                "Predictions represent extrapolation beyond the calibrated range."
            )

        if abs(steam_to_feed - 1.33) > 1e-3:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"IN_DOMAIN=False: Steam-to-Feed ratio {steam_to_feed:.2f} differs from the single calibrated ratio (1.33 m³/kg). "
                "Dataset C contains only single-steam fluidized bed runs."
            )

        has_er = 0
        er_val = 0.0
        has_steam = 1
        steam_val = steam_to_feed
        rf_fb = 1
        rf_plasma = 0

    # 3. Assemble Feature Vector (12 features for v2)
    feed_flags = [1 if canonical_feed == f else 0 for f in _FEED_LIST]
    
    # Feature vector layout:
    # [Temperature_C, Has_ER, ER, Has_Steam, Steam_to_Feed, Reactor_Fluidized_Bed, Reactor_Plasma,
    #  Feed_Feed_MW-S1, Feed_Feed_MW-S2, Feed_Feed_MW-S3, Feed_Feed_MW-S4, Feed_Feed_MW-S5]
    feat_vector = np.array([[
        temperature_c,
        has_er,
        er_val,
        has_steam,
        steam_val,
        rf_fb,
        rf_plasma
    ] + feed_flags], dtype=float)

    # 4. Predict with Ensemble Tree Spread
    predictions = {}
    uncertainty = {}

    for tgt in _TARGET_NAMES:
        model = _MODELS[tgt]
        # Query individual trees
        tree_preds = np.array([tree.predict(feat_vector)[0] for tree in model.estimators_])
        
        point_mean = float(np.mean(tree_preds))
        std_val = float(np.std(tree_preds))
        p10_val = float(np.percentile(tree_preds, 10))
        p90_val = float(np.percentile(tree_preds, 90))

        predictions[tgt] = round(point_mean, 2)
        uncertainty[tgt] = {
            'std': round(std_val, 2),
            'p10': round(p10_val, 2),
            'p90': round(p90_val, 2),
            'formatted': f"{point_mean:.2f} ± {std_val:.2f}"
        }

    return {
        'status': status,
        'in_domain': in_domain,
        'warnings': warnings,
        'inputs': {
            'Feed_ID': canonical_feed,
            'Reactor_Type': reactor_type,
            'Temperature_C': temperature_c,
            'ER': er if reactor_type == 'Plasma' else 'NR (N/A)',
            'Steam_to_Feed': steam_to_feed if reactor_type == 'Fluidized_Bed' else 'NR (N/A)'
        },
        'predictions': predictions,
        'uncertainty': uncertainty
    }


if __name__ == '__main__':
    print("=" * 80)
    print("DIGITAL TWIN V2 WITH UNCERTAINTY QUANTIFICATION")
    print("=" * 80)

    # Test Case 1: In-Domain Plasma (MW-S1, 1000°C, ER=0.25)
    ex1 = run_digital_twin('Feed_MW-S1', 'Plasma', 1000.0, er=0.25)
    print("\n--- Example 1: Plasma Gasification (Feed MW-S1, 1000°C, ER=0.25) ---")
    print("Status      :", ex1['status'], f"(In Domain: {ex1['in_domain']})")
    print("Predictions :", ex1['predictions'])
    print("Uncertainty :", {k: v['formatted'] for k, v in ex1['uncertainty'].items()})

    # Test Case 2: In-Domain Fluidized Bed (MW-S4, 1050°C, Steam=1.33)
    ex2 = run_digital_twin('Feed_MW-S4', 'Fluidized_Bed', 1050.0, steam_to_feed=1.33)
    print("\n--- Example 2: Fluidized Bed (Feed MW-S4 CPMW, 1050°C, Steam=1.33) ---")
    print("Status      :", ex2['status'], f"(In Domain: {ex2['in_domain']})")
    print("Predictions :", ex2['predictions'])
    print("Uncertainty :", {k: v['formatted'] for k, v in ex2['uncertainty'].items()})

    # Test Case 3: Invalid Regime (Plasma < 500°C)
    ex3 = run_digital_twin('Feed_MW-S2', 'Plasma', 450.0, er=0.20)
    print("\n--- Example 3: Invalid Low-Temperature Plasma (<500°C) ---")
    print("Status      :", ex3['status'], f"(In Domain: {ex3['in_domain']})")
    print("Warnings    :", ex3['warnings'])
    print("=" * 80)
