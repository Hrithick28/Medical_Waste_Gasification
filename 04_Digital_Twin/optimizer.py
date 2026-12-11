"""
================================================================================
DIGITAL TWIN OPERATING CONDITIONS OPTIMIZER (IN-DOMAIN GRID SEARCH)
================================================================================
Finds optimal operating parameters for medical waste gasification within the
verified surrogate training domain.

Objectives supported:
  1. 'max_h2': Maximize Hydrogen production (H2 vol%)
  2. 'max_lhv': Maximize Syngas Heating Value (Syngas LHV, MJ/Nm3)
  3. 'min_cost_per_mj': Minimize Levelized Operating Cost per MJ of Syngas (₹/MJ)

Strict Domain Rules:
  - Searches strictly INSIDE verified domain bounds:
      * Plasma: T in [700, 1200] °C, ER in [0.15, 0.35]
      * Fluidized Bed: T in [900, 1125] °C, Steam_to_Feed = 1.33
  - No extrapolation or unverified search allowed.
  - Returns best operating point with uncertainty intervals and grid search notice.
================================================================================
"""

import os
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

# Import digital twin
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from digital_twin import run_digital_twin, FEED_ALIASES

# TEA cost parameters for min_cost_per_mj objective
USD_TO_INR_RATE = 96.5
CAPEX_PER_TPD_PLASMA_INR = 450000.0 * USD_TO_INR_RATE
CAPEX_PER_TPD_FB_INR = 320000.0 * USD_TO_INR_RATE
ELEC_RATE_INR = 9.50


def compute_cost_per_mj(reactor_type: str, lhv_mj_nm3: float, capacity_tpd: float = 10.0) -> float:
    """Computes operating cost per MJ of syngas produced (₹/MJ)."""
    if lhv_mj_nm3 <= 0:
        return 1e6
    annual_days = 330.0
    annual_feed_kg = capacity_tpd * 1000.0 * annual_days
    
    # Capital and Base OPEX
    if reactor_type == 'Plasma':
        total_capex = capacity_tpd * CAPEX_PER_TPD_PLASMA_INR
        parasitic_kwh_kg = 0.85
    else:
        total_capex = capacity_tpd * CAPEX_PER_TPD_FB_INR
        parasitic_kwh_kg = 0.25
        
    annual_base_opex = total_capex * 0.08
    annual_parasitic_elec_cost = (annual_feed_kg * parasitic_kwh_kg) * ELEC_RATE_INR
    total_annual_opex = annual_base_opex + annual_parasitic_elec_cost
    
    # Annual syngas energy
    annual_syngas_nm3 = annual_feed_kg * 2.2  # 2.2 Nm3/kg
    annual_energy_mj = annual_syngas_nm3 * lhv_mj_nm3
    
    if annual_energy_mj <= 0:
        return 1e6
    cost_per_mj = total_annual_opex / annual_energy_mj
    return cost_per_mj


def optimize_operating_conditions(feed_id: str, reactor_type: str, objective: str = 'max_h2') -> dict:
    """
    Grid-searches strictly within the verified in-domain parameter space.

    Parameters:
    -----------
    feed_id : str
        'Feed_MW-S1' through 'Feed_MW-S5' (or 'Feed_A', 'Feed_B')
    reactor_type : str
        'Plasma' or 'Fluidized_Bed'
    objective : str
        'max_h2' (Maximize H2 %), 'max_lhv' (Maximize Syngas LHV), or 'min_cost_per_mj' (Minimize Cost ₹/MJ)

    Returns:
    --------
    dict containing best parameters, prediction, uncertainty spread, and comparison grid table.
    """
    canonical_feed = FEED_ALIASES.get(feed_id, feed_id)
    
    if reactor_type == 'Plasma':
        temp_grid = np.linspace(700.0, 1200.0, 21)   # 25 °C resolution
        er_grid = np.linspace(0.15, 0.35, 9)          # 0.025 resolution
        cases = [{'T': t, 'ER': er, 'Steam': None} for t in temp_grid for er in er_grid]
    else:
        temp_grid = np.linspace(900.0, 1125.0, 10)   # 25 °C resolution
        steam_grid = [1.33]                           # strictly verified single steam ratio
        cases = [{'T': t, 'ER': None, 'Steam': s} for t in temp_grid for s in steam_grid]

    evaluated_points = []
    best_score = -1e9 if objective in ['max_h2', 'max_lhv'] else 1e9
    best_case = None

    for c in cases:
        res = run_digital_twin(
            feed_id=canonical_feed,
            reactor_type=reactor_type,
            temperature_c=c['T'],
            er=c['ER'],
            steam_to_feed=c['Steam']
        )
        if not res['in_domain']:
            continue

        preds = res['predictions']
        lhv = preds['Syngas_LHV']
        h2 = preds['H2_pct']
        cost_mj = compute_cost_per_mj(reactor_type, lhv)

        if objective == 'max_h2':
            score = h2
            is_better = score > best_score
        elif objective == 'max_lhv':
            score = lhv
            is_better = score > best_score
        elif objective == 'min_cost_per_mj':
            score = cost_mj
            is_better = score < best_score
        else:
            raise ValueError(f"Unknown objective: {objective}. Use 'max_h2', 'max_lhv', or 'min_cost_per_mj'.")

        point_data = {
            'Temperature_C': c['T'],
            'ER': c['ER'] if c['ER'] is not None else 'NR',
            'Steam_to_Feed': c['Steam'] if c['Steam'] is not None else 'NR',
            'H2_pct': h2,
            'CO_pct': preds['CO_pct'],
            'CO2_pct': preds['CO2_pct'],
            'CH4_pct': preds['CH4_pct'],
            'Syngas_LHV': lhv,
            'Cost_per_MJ_INR': round(cost_mj, 3),
            'Score': score,
            'Full_Result': res
        }
        evaluated_points.append(point_data)

        if is_better:
            best_score = score
            best_case = point_data

    df_grid = pd.DataFrame(evaluated_points)
    
    # Sort grid by score
    ascending = True if objective == 'min_cost_per_mj' else False
    df_grid = df_grid.sort_values(by='Score', ascending=ascending).reset_index(drop=True)

    obj_labels = {
        'max_h2': 'Maximize Hydrogen Yield (H₂ vol%)',
        'max_lhv': 'Maximize Syngas Energy Content (LHV MJ/Nm³)',
        'min_cost_per_mj': 'Minimize Syngas Production Cost (₹/MJ)'
    }

    return {
        'feed_id': canonical_feed,
        'reactor_type': reactor_type,
        'objective': objective,
        'objective_label': obj_labels.get(objective, objective),
        'best_conditions': {
            'Temperature_C': best_case['Temperature_C'],
            'ER': best_case['ER'],
            'Steam_to_Feed': best_case['Steam_to_Feed']
        },
        'best_predictions': best_case['Full_Result']['predictions'],
        'best_uncertainty': best_case['Full_Result']['uncertainty'],
        'best_cost_per_mj_inr': best_case['Cost_per_MJ_INR'],
        'top_5_points': df_grid.head(5).drop(columns=['Full_Result']).to_dict(orient='records'),
        'total_in_domain_points_evaluated': len(evaluated_points),
        'notice': (
            "NOTICE: Optimal conditions are identified via structured grid-search over verified DWSIM-simulated/interpolated "
            "regimes. This represents an in-domain mathematical optimum of the surrogate, not an experimental guarantee."
        )
    }


if __name__ == '__main__':
    print("=" * 80)
    print("OPTIMIZER DEMONSTRATION")
    print("=" * 80)

    # Test 1: Maximize H2 for Feed MW-S1 in Plasma
    opt1 = optimize_operating_conditions('Feed_MW-S1', 'Plasma', 'max_h2')
    print("\n--- Optimization 1: Maximize H2 (Feed MW-S1, Plasma) ---")
    print("Best Operating Point:", opt1['best_conditions'])
    print("Predicted Syngas    :", opt1['best_predictions'])
    print("Uncertainty         :", {k: v['formatted'] for k, v in opt1['best_uncertainty'].items()})
    print("Syngas Cost (₹/MJ)  :", f"₹{opt1['best_cost_per_mj_inr']:.2f}/MJ")

    # Test 2: Maximize LHV for Feed MW-S4 in Fluidized Bed
    opt2 = optimize_operating_conditions('Feed_MW-S4', 'Fluidized_Bed', 'max_lhv')
    print("\n--- Optimization 2: Maximize LHV (Feed MW-S4, Fluidized Bed) ---")
    print("Best Operating Point:", opt2['best_conditions'])
    print("Predicted Syngas    :", opt2['best_predictions'])
    print("Uncertainty         :", {k: v['formatted'] for k, v in opt2['best_uncertainty'].items()})
    print("Syngas Cost (₹/MJ)  :", f"₹{opt2['best_cost_per_mj_inr']:.2f}/MJ")

    # Test 3: Minimize Cost per MJ for Feed MW-S2 in Plasma
    opt3 = optimize_operating_conditions('Feed_MW-S2', 'Plasma', 'min_cost_per_mj')
    print("\n--- Optimization 3: Minimize Cost/MJ (Feed MW-S2, Plasma) ---")
    print("Best Operating Point:", opt3['best_conditions'])
    print("Predicted Syngas    :", opt3['best_predictions'])
    print("Uncertainty         :", {k: v['formatted'] for k, v in opt3['best_uncertainty'].items()})
    print("Syngas Cost (₹/MJ)  :", f"₹{opt3['best_cost_per_mj_inr']:.2f}/MJ")
    print("=" * 80)
