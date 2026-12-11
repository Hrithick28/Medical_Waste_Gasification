"""
================================================================================
TECHNO-ECONOMIC ANALYSIS (TEA) MODULE — INR CURRENCY STANDARDIZED
================================================================================
Stage 7: Decentralized Medical Waste Gasification TEA
Connects directly to the Digital Twin surrogate model to calculate preliminary
CAPEX, OPEX, avoided disposal savings, energy revenues, and simple payback in INR (₹).
================================================================================
"""

import os
import sys

# Import Digital Twin
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
dt_dir = os.path.join(project_root, '04_Digital_Twin')
if dt_dir not in sys.path:
    sys.path.append(dt_dir)

from digital_twin import run_digital_twin

# Documented Currency Exchange Rate
USD_TO_INR_RATE = 96.5  # Approximate mid-market rate as of late July 2026 — a documented assumption, update periodically.


def format_inr(number: float) -> str:
    """
    Formats a numeric currency value into Indian numbering system (Lakhs & Crores).
    """
    if number is None:
        return "N/A"
    abs_num = abs(number)
    sign = "-" if number < 0 else ""
    if abs_num >= 10000000:  # 1 Crore
        return f"{sign}₹{abs_num / 10000000:.2f} Cr"
    elif abs_num >= 100000:   # 1 Lakh
        return f"{sign}₹{abs_num / 100000:.2f} Lakhs"
    else:
        return f"{sign}₹{abs_num:,.0f}"


# Baseline Economic Assumptions Register with explicit Provenance Tags
TEA_ASSUMPTIONS = {
    'usd_to_inr_rate': {
        'value': USD_TO_INR_RATE,
        'unit': 'INR / USD',
        'tag': 'assumed',
        'justification': 'Approximate mid-market rate as of late July 2026 — a documented assumption, update periodically.'
    },
    'plant_capacity_tpd': {
        'value': 10.0,
        'unit': 'tonnes/day',
        'tag': 'scenario-based',
        'justification': 'Representative decentralized on-site hospital or regional cluster medical waste capacity.'
    },
    'operating_days_per_year': {
        'value': 330.0,
        'unit': 'days/year',
        'tag': 'assumed',
        'justification': 'Typical industrial gasifier annual availability allowing 35 days maintenance/downtime.'
    },
    'capex_per_tpd_plasma_usd': {
        'value': 450000.0,
        'unit': 'USD / (tonne/day capacity)',
        'tag': 'literature-based',
        'justification': 'Derived from decentralized plasma gasification cost benchmarks (Zhou et al. 2024 P05, Table 5).'
    },
    'capex_per_tpd_fb_usd': {
        'value': 320000.0,
        'unit': 'USD / (tonne/day capacity)',
        'tag': 'literature-based',
        'justification': 'Standard pilot/commercial fluidized bed gasifier capital benchmark without plasma power supply.'
    },
    'opex_pct_of_capex': {
        'value': 0.08,
        'unit': 'fraction of CAPEX / year',
        'tag': 'assumed',
        'justification': 'Standard chemical engineering heuristic covering fixed maintenance, labor, and plant insurance (8% CAPEX/yr).'
    },
    'waste_disposal_tipping_fee_usd': {
        'value': 350.0,
        'unit': 'USD / tonne waste',
        'tag': 'literature-based',
        'justification': 'Reported hazardous medical waste autoclave/incineration tipping fee range ($300-$500/t) in industrial benchmarks.'
    },
    'syngas_yield_nm3_per_kg': {
        'value': 2.2,
        'unit': 'Nm3 syngas / kg waste',
        'tag': 'estimated',
        'justification': 'Calculated average syngas yield from DWSIM mass balances for medical waste polyolefin blends.'
    },
    'electricity_tariff_inr_per_kwh': {
        'value': 9.50,
        'unit': '₹ / kWh',
        'tag': 'scenario-based',
        'justification': 'Commercial/industrial peak grid tariff in India for syngas power displacement credit.'
    },
    'parasitic_power_plasma_kwh_per_kg': {
        'value': 0.85,
        'unit': 'kWh / kg waste',
        'tag': 'literature-based',
        'justification': 'Plasma torch specific power consumption reported in Erdogan & Yilmazoglu 2021 (P01) and Zhou et al. 2024 (P05).'
    },
    'parasitic_power_fb_kwh_per_kg': {
        'value': 0.25,
        'unit': 'kWh / kg waste',
        'tag': 'assumed',
        'justification': 'Blower, compressor, steam generation, and mechanical feed handling electrical load for fluidized bed.'
    },
    'syngas_power_conversion_eff': {
        'value': 0.32,
        'unit': 'efficiency (fraction)',
        'tag': 'assumed',
        'justification': 'Combined heat and power (CHP) or gas engine electrical generation efficiency (32%).'
    }
}


def calculate_tea(feed_id: str, reactor_type: str, temperature_c: float,
                  er: float = None, steam_to_feed: float = None,
                  plant_capacity_tpd: float = None,
                  custom_tipping_fee_inr_per_tonne: float = None) -> dict:
    """
    Computes techno-economic indicators standardized in Indian Rupees (₹, INR).

    Parameters:
    -----------
    feed_id : str
        'Feed_A' or 'Feed_B'
    reactor_type : str
        'Plasma' or 'Fluidized_Bed'
    temperature_c : float
        Reactor temperature in °C
    er : float, optional
        Equivalence ratio (Plasma only)
    steam_to_feed : float, optional
        Steam to feed ratio (Fluidized Bed only)
    plant_capacity_tpd : float, optional
        Capacity in metric tonnes per day (default: 10 tpd)
    custom_tipping_fee_inr_per_tonne : float, optional
        Avoided tipping fee in ₹/tonne (default: converted from $350/t @ 96.5 = ₹33,775/t)

    Returns:
    --------
    dict containing tagged CAPEX, OPEX, Revenues, Net Benefit, Payback, formatted strings, and Digital Twin outputs.
    """
    # 1. Execute Digital Twin Prediction
    dt_res = run_digital_twin(feed_id, reactor_type, temperature_c, er=er, steam_to_feed=steam_to_feed)
    preds = dt_res['predictions']
    syngas_lhv_mj_nm3 = preds['Syngas_LHV']

    # 2. Plant Scale & Mass Throughput
    capacity_tpd = plant_capacity_tpd if plant_capacity_tpd is not None else TEA_ASSUMPTIONS['plant_capacity_tpd']['value']
    annual_days = TEA_ASSUMPTIONS['operating_days_per_year']['value']
    annual_feed_tonnes = capacity_tpd * annual_days
    annual_feed_kg = annual_feed_tonnes * 1000.0

    # 3. Capital Expenditure (CAPEX in INR)
    if reactor_type == 'Plasma':
        unit_capex_usd = TEA_ASSUMPTIONS['capex_per_tpd_plasma_usd']['value']
        unit_capex_tag = TEA_ASSUMPTIONS['capex_per_tpd_plasma_usd']['tag']
    else:
        unit_capex_usd = TEA_ASSUMPTIONS['capex_per_tpd_fb_usd']['value']
        unit_capex_tag = TEA_ASSUMPTIONS['capex_per_tpd_fb_usd']['tag']

    total_capex_usd = capacity_tpd * unit_capex_usd
    total_capex_inr = total_capex_usd * USD_TO_INR_RATE

    # 4. Operating Expenditure (OPEX in INR)
    opex_pct = TEA_ASSUMPTIONS['opex_pct_of_capex']['value']
    base_opex_inr = total_capex_inr * opex_pct

    # Parasitic electricity cost
    if reactor_type == 'Plasma':
        parasitic_kwh_per_kg = TEA_ASSUMPTIONS['parasitic_power_plasma_kwh_per_kg']['value']
    else:
        parasitic_kwh_per_kg = TEA_ASSUMPTIONS['parasitic_power_fb_kwh_per_kg']['value']

    elec_rate_inr = TEA_ASSUMPTIONS['electricity_tariff_inr_per_kwh']['value']
    annual_parasitic_elec_kwh = annual_feed_kg * parasitic_kwh_per_kg
    annual_parasitic_elec_cost_inr = annual_parasitic_elec_kwh * elec_rate_inr

    total_annual_opex_inr = base_opex_inr + annual_parasitic_elec_cost_inr

    # 5. Revenue Streams in INR
    # A. Avoided Medical Waste Disposal Cost (Tipping Fee Revenue)
    if custom_tipping_fee_inr_per_tonne is not None:
        tipping_fee_inr = custom_tipping_fee_inr_per_tonne
    else:
        tipping_fee_usd = TEA_ASSUMPTIONS['waste_disposal_tipping_fee_usd']['value']
        tipping_fee_inr = tipping_fee_usd * USD_TO_INR_RATE  # ~₹33,775 / tonne

    annual_avoided_disposal_revenue_inr = annual_feed_tonnes * tipping_fee_inr

    # B. Syngas Energy Value (Electricity generation credit)
    syngas_yield = TEA_ASSUMPTIONS['syngas_yield_nm3_per_kg']['value']
    annual_syngas_nm3 = annual_feed_kg * syngas_yield
    annual_thermal_mj = annual_syngas_nm3 * syngas_lhv_mj_nm3
    thermal_kwh = annual_thermal_mj / 3.6
    gen_eff = TEA_ASSUMPTIONS['syngas_power_conversion_eff']['value']
    annual_gross_elec_kwh = thermal_kwh * gen_eff
    annual_energy_revenue_inr = annual_gross_elec_kwh * elec_rate_inr

    total_annual_revenue_inr = annual_avoided_disposal_revenue_inr + annual_energy_revenue_inr

    # 6. Net Annual Benefit & Simple Payback
    net_annual_benefit_inr = total_annual_revenue_inr - total_annual_opex_inr
    if net_annual_benefit_inr > 0:
        simple_payback_years = round(total_capex_inr / net_annual_benefit_inr, 2)
    else:
        simple_payback_years = "Negative Benefit / No Payback"

    return {
        'Digital_Twin_Outputs': dt_res,
        'Plant_Specifications': {
            'Plant_Capacity_TPD': {'value': capacity_tpd, 'unit': 'tonnes/day', 'tag': 'scenario-based'},
            'Annual_Waste_Processed': {'value': round(annual_feed_tonnes, 1), 'unit': 'tonnes/year', 'tag': 'estimated'},
            'Operating_Days': {'value': annual_days, 'unit': 'days/year', 'tag': 'assumed'},
            'USD_to_INR_Exchange_Rate': {'value': USD_TO_INR_RATE, 'unit': '₹ / USD', 'tag': 'assumed'}
        },
        'Financial_Results': {
            'Total_CAPEX': {
                'raw_value': round(total_capex_inr, 2),
                'formatted': format_inr(total_capex_inr),
                'unit': 'INR (₹)',
                'tag': unit_capex_tag
            },
            'Annual_Base_OPEX': {
                'raw_value': round(base_opex_inr, 2),
                'formatted': format_inr(base_opex_inr),
                'unit': 'INR (₹) / year',
                'tag': 'assumed'
            },
            'Annual_Parasitic_Electricity_Cost': {
                'raw_value': round(annual_parasitic_elec_cost_inr, 2),
                'formatted': format_inr(annual_parasitic_elec_cost_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Total_Annual_OPEX': {
                'raw_value': round(total_annual_opex_inr, 2),
                'formatted': format_inr(total_annual_opex_inr),
                'unit': 'INR (₹) / year',
                'tag': 'estimated'
            },
            'Annual_Avoided_Disposal_Savings': {
                'raw_value': round(annual_avoided_disposal_revenue_inr, 2),
                'formatted': format_inr(annual_avoided_disposal_revenue_inr),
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
                'raw_value': round(total_annual_revenue_inr, 2),
                'formatted': format_inr(total_annual_revenue_inr),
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
                'raw_value': simple_payback_years,
                'formatted': f"{simple_payback_years} Years" if isinstance(simple_payback_years, (int, float)) else str(simple_payback_years),
                'unit': 'years',
                'tag': 'estimated'
            }
        },
        'Assumptions_Register': TEA_ASSUMPTIONS
    }


if __name__ == '__main__':
    print("=" * 80)
    print("TECHNO-ECONOMIC ANALYSIS (TEA) RUN — INR CURRENCY STANDARDIZED")
    print("=" * 80)

    res = calculate_tea(feed_id='Feed_A', reactor_type='Plasma', temperature_c=1000.0, er=0.25, plant_capacity_tpd=10.0)

    print("\n--- Digital Twin Syngas Predictions ---")
    for k, v in res['Digital_Twin_Outputs']['predictions'].items():
        print(f"  {k:<15}: {v}")

    print("\n--- Financial & Economic Results in INR (Every Value Tagged) ---")
    for k, d in res['Financial_Results'].items():
        print(f"  {k:<38}: {d['formatted']:<18} ({d['raw_value']}) [Tag: {d['tag']}]")

    print("\n" + "=" * 80)
