"""
================================================================================
DECENTRALIZED DEPLOYMENT SCALING CALCULATOR (INR STANDARDIZED)
================================================================================
Calculates multi-unit modular deployment sizing and full TEA financials for
on-site decentralized medical waste gasification facilities.

Scaling Logic:
  - Total Waste Generation (kg/day) / Per-Unit Capacity (kg/day) = Modular Units
  - Units are rounded up to the nearest integer ceil(Total / Unit_Capacity).
  - Total installed capacity = num_units * unit_capacity (kg/day) = num_units * unit_capacity / 1000 (TPD).
  - CAPEX and base OPEX scale proportionally with the number of modular units installed.
  - All economic outputs tagged with provenance: literature-based, assumed, estimated, or scenario-based.

Default Assumptions:
  - Per-unit capacity default = 50 kg/day (explicitly ASSUMED pilot modular scale, user-editable).
  - Illustrative Presets:
      * Small Clinic / PHC: 20 kg/day (illustrative example)
      * District Hospital: 150 kg/day (illustrative example)
      * Regional Hospital Cluster: 500 kg/day (illustrative example)
      * Large Medical College: 1,500 kg/day (illustrative example)
================================================================================
"""

import os
import sys
import math

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if os.path.join(project_root, '04_Digital_Twin') not in sys.path:
    sys.path.insert(0, os.path.join(project_root, '04_Digital_Twin'))

from tea_calculations import calculate_tea, format_inr, USD_TO_INR_RATE, TEA_ASSUMPTIONS

# Modular Scaling Assumptions Register
SCALING_ASSUMPTIONS = {
    'default_unit_capacity_kg_day': {
        'value': 50.0,
        'unit': 'kg/day per module',
        'tag': 'assumed',
        'justification': (
            'ASSUMED pilot/commercial modular reactor capacity. NOT reported in literature papers '
            '(bench units were ~0.32 kg/day). Fully user-editable in the interface.'
        )
    },
    'scaling_rule': {
        'value': 'Linear Modular Integer Sizing: Ceil(Total / Unit_Capacity)',
        'unit': 'discrete units',
        'tag': 'assumed',
        'justification': 'Modular parallelization heuristic where each gasifier unit operates independently with shared utilities.'
    },
    'facility_presets': {
        'small_clinic': {'name': 'Small Clinic / PHC', 'waste_kg_day': 20.0, 'tag': 'scenario-based', 'note': 'Illustrative facility example'},
        'district_hospital': {'name': 'District Hospital', 'waste_kg_day': 150.0, 'tag': 'scenario-based', 'note': 'Illustrative facility example'},
        'regional_cluster': {'name': 'Regional Hospital Cluster', 'waste_kg_day': 500.0, 'tag': 'scenario-based', 'note': 'Illustrative facility example'},
        'large_medical_college': {'name': 'Large Medical College', 'waste_kg_day': 1500.0, 'tag': 'scenario-based', 'note': 'Illustrative facility example'}
    }
}


def calculate_deployment_scaling(daily_waste_kg: float,
                                 unit_capacity_kg: float = 50.0,
                                 feed_id: str = 'Feed_MW-S1',
                                 reactor_type: str = 'Plasma',
                                 temperature_c: float = 1000.0,
                                 er: float = 0.25,
                                 steam_to_feed: float = 1.33,
                                 custom_tipping_fee_inr: float = 33775.0) -> dict:
    """
    Computes modular reactor scaling and scaled TEA metrics.

    Parameters:
    -----------
    daily_waste_kg : float
        Total daily medical waste generation in kg/day.
    unit_capacity_kg : float
        Throughput capacity per modular reactor unit in kg/day (default: 50 kg/day assumed).
    feed_id : str
        Feedstock identifier ('Feed_MW-S1' to 'Feed_MW-S5')
    reactor_type : str
        'Plasma' or 'Fluidized_Bed'
    temperature_c : float
        Operating temperature in °C
    er : float
        Equivalence ratio (Plasma)
    steam_to_feed : float
        Steam-to-feed ratio (Fluidized Bed)
    custom_tipping_fee_inr : float
        Avoided tipping fee in ₹/tonne (default: ₹33,775/tonne)

    Returns:
    --------
    dict containing modular sizing, scaled CAPEX/OPEX, revenue streams, and provenance tags.
    """
    daily_waste_kg = max(1.0, float(daily_waste_kg))
    unit_capacity_kg = max(1.0, float(unit_capacity_kg))

    # 1. Modular Sizing (Integer units rounded up)
    num_units = math.ceil(daily_waste_kg / unit_capacity_kg)
    installed_capacity_kg_day = num_units * unit_capacity_kg
    installed_capacity_tpd = installed_capacity_kg_day / 1000.0
    actual_throughput_tpd = daily_waste_kg / 1000.0
    capacity_utilization_pct = (daily_waste_kg / installed_capacity_kg_day) * 100.0

    # 2. Scaled TEA calculation based on installed capacity and actual throughput
    annual_days = 330.0
    annual_actual_tonnes = actual_throughput_tpd * annual_days
    annual_actual_kg = annual_actual_tonnes * 1000.0

    # Run base TEA for unit specifications
    base_tea = calculate_tea(
        feed_id=feed_id,
        reactor_type=reactor_type,
        temperature_c=temperature_c,
        er=er,
        steam_to_feed=steam_to_feed,
        plant_capacity_tpd=installed_capacity_tpd,
        custom_tipping_fee_inr_per_tonne=custom_tipping_fee_inr
    )

    preds = base_tea['Digital_Twin_Outputs']['predictions']
    lhv = preds['Syngas_LHV']

    # Scaled CAPEX
    if reactor_type == 'Plasma':
        unit_capex_usd = 450000.0
        capex_tag = 'literature-based'
        parasitic_kwh_kg = 0.85
    else:
        unit_capex_usd = 320000.0
        capex_tag = 'literature-based'
        parasitic_kwh_kg = 0.25

    total_capex_inr = installed_capacity_tpd * unit_capex_usd * USD_TO_INR_RATE
    single_module_capex_inr = total_capex_inr / num_units

    # Scaled OPEX
    base_opex_inr = total_capex_inr * 0.08  # 8% of CAPEX
    elec_rate_inr = 9.50
    annual_parasitic_cost_inr = (annual_actual_kg * parasitic_kwh_kg) * elec_rate_inr
    total_annual_opex_inr = base_opex_inr + annual_parasitic_cost_inr

    # Scaled Revenues (based on actual waste processed)
    avoided_tipping_revenue_inr = annual_actual_tonnes * custom_tipping_fee_inr
    
    annual_syngas_nm3 = annual_actual_kg * 2.2
    annual_thermal_mj = annual_syngas_nm3 * lhv
    annual_elec_kwh = (annual_thermal_mj / 3.6) * 0.32
    annual_energy_revenue_inr = annual_elec_kwh * elec_rate_inr

    gross_revenue_inr = avoided_tipping_revenue_inr + annual_energy_revenue_inr
    net_annual_benefit_inr = gross_revenue_inr - total_annual_opex_inr

    if net_annual_benefit_inr > 0:
        payback_years = round(total_capex_inr / net_annual_benefit_inr, 2)
    else:
        payback_years = "Negative Benefit / No Payback"

    return {
        'Deployment_Specifications': {
            'Daily_Waste_Generation_kg': {'value': daily_waste_kg, 'unit': 'kg/day', 'tag': 'scenario-based'},
            'Per_Unit_Capacity_kg': {'value': unit_capacity_kg, 'unit': 'kg/day per module', 'tag': 'assumed'},
            'Required_Units_Count': {'value': num_units, 'unit': 'modular units', 'tag': 'estimated'},
            'Installed_Total_Capacity_kg_day': {'value': installed_capacity_kg_day, 'unit': 'kg/day', 'tag': 'estimated'},
            'Installed_Total_Capacity_TPD': {'value': round(installed_capacity_tpd, 3), 'unit': 'tonnes/day', 'tag': 'estimated'},
            'Capacity_Utilization_pct': {'value': round(capacity_utilization_pct, 1), 'unit': '%', 'tag': 'estimated'},
            'Annual_Waste_Processed_tonnes': {'value': round(annual_actual_tonnes, 2), 'unit': 'tonnes/year', 'tag': 'estimated'}
        },
        'Financial_Results': {
            'Single_Module_CAPEX': {
                'raw_value': round(single_module_capex_inr, 2),
                'formatted': format_inr(single_module_capex_inr),
                'unit': 'INR (₹)',
                'tag': capex_tag
            },
            'Total_Installed_CAPEX': {
                'raw_value': round(total_capex_inr, 2),
                'formatted': format_inr(total_capex_inr),
                'unit': 'INR (₹)',
                'tag': capex_tag
            },
            'Total_Annual_OPEX': {
                'raw_value': round(total_annual_opex_inr, 2),
                'formatted': format_inr(total_annual_opex_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Annual_Avoided_Disposal_Savings': {
                'raw_value': round(avoided_tipping_revenue_inr, 2),
                'formatted': format_inr(avoided_tipping_revenue_inr),
                'unit': 'INR (₹) / year',
                'tag': 'literature-based'
            },
            'Annual_Syngas_Energy_Revenue': {
                'raw_value': round(annual_energy_revenue_inr, 2),
                'formatted': format_inr(annual_energy_revenue_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Total_Annual_Gross_Revenue': {
                'raw_value': round(gross_revenue_inr, 2),
                'formatted': format_inr(gross_revenue_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Net_Annual_Benefit': {
                'raw_value': round(net_annual_benefit_inr, 2),
                'formatted': format_inr(net_annual_benefit_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Simple_Payback_Period': {
                'raw_value': payback_years,
                'formatted': f"{payback_years} Years" if isinstance(payback_years, (int, float)) else str(payback_years),
                'unit': 'years',
                'tag': 'estimated'
            }
        },
        'Digital_Twin_Outputs': base_tea['Digital_Twin_Outputs'],
        'Scaling_Assumptions': SCALING_ASSUMPTIONS
    }


if __name__ == '__main__':
    print("=" * 80)
    print("DECENTRALIZED SCALING CALCULATOR DEMONSTRATION")
    print("=" * 80)

    # Preset 1: District Hospital (150 kg/day, 50 kg/day unit capacity -> 3 units)
    res_hosp = calculate_deployment_scaling(daily_waste_kg=150.0, unit_capacity_kg=50.0, feed_id='Feed_MW-S1', reactor_type='Plasma')
    print("\n--- Example: District Hospital (150 kg/day generation, 50 kg/unit module) ---")
    print("Required Units    :", res_hosp['Deployment_Specifications']['Required_Units_Count']['value'])
    print("Installed Capacity:", res_hosp['Deployment_Specifications']['Installed_Total_Capacity_kg_day']['value'], "kg/day")
    print("Total CAPEX       :", res_hosp['Financial_Results']['Total_Installed_CAPEX']['formatted'])
    print("Annual Net Benefit:", res_hosp['Financial_Results']['Net_Annual_Benefit']['formatted'])
    print("Simple Payback    :", res_hosp['Financial_Results']['Simple_Payback_Period']['formatted'])
    print("=" * 80)
