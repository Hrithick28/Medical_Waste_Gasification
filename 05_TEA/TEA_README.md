# Stage 7: Techno-Economic Analysis (TEA) Documentation & Assumptions Register (INR Currency Standardized)

**Location:** `05_TEA\`  
**Module:** `tea_calculations.py`  
**Date:** 2026-10-03  

---

## 1. Overview & Methodological Scope

The **TEA module** evaluates the preliminary economics of decentralized medical waste gasification facilities (typically 5 to 20 metric tonnes/day capacity) standardized in **Indian Rupees (₹, INR)** using Indian numbering formatting (Lakhs and Crores).

It dynamically pulls syngas heating values ($\text{Syngas\_LHV}$) and composition from the **Digital Twin surrogate model** to calculate:
- Capital Expenditure (CAPEX) in ₹
- Operating Expenditure (OPEX) in ₹/year
- Syngas Electricity Energy Value in ₹/year
- Avoided Medical Waste Disposal Tipping Fee Savings in ₹/year
- Net Annual Benefit in ₹/year
- Simple Payback Period in Years

---

## 2. Complete Economic Assumptions Register

Every economic parameter used in the calculations carries an explicit provenance tag (`literature-based`, `assumed`, `estimated`, or `scenario-based`):

| Parameter Name | Default Value | Units | Provenance Tag | Justification / Literature Source |
|:---|:---:|:---:|:---:|:---|
| `usd_to_inr_rate` | `96.5` | $\text{₹ / USD}$ | **assumed** | Approximate mid-market rate as of late July 2026 — a documented assumption, update periodically. |
| `plant_capacity_tpd` | `10.0` | $\text{tonnes/day}$ | **scenario-based** | Baseline decentralized on-site hospital or regional cluster medical waste processing capacity. |
| `operating_days_per_year` | `330.0` | $\text{days/year}$ | **assumed** | Typical industrial thermal gasifier availability allowing 35 days/year maintenance and downtime. |
| `capex_per_tpd_plasma_usd` | `$450,000` (₹4.34 Cr) | $\text{USD / (t/d cap)}$ | **literature-based** | Decentralized plasma gasification equipment cost benchmarks reported in Zhou et al. 2024 (P05, Table 5). |
| `capex_per_tpd_fb_usd` | `$320,000` (₹3.09 Cr) | $\text{USD / (t/d cap)}$ | **literature-based** | Standard pilot/commercial fluidized bed gasifier capital benchmark without plasma power supply. |
| `opex_pct_of_capex` | `0.08` ($8\%$) | $\text{fraction/yr}$ | **assumed** | Standard chemical engineering design heuristic covering fixed maintenance, labor, and plant insurance. |
| `waste_disposal_tipping_fee_usd` | `$350.0` (₹33,775/t) | $\text{USD / tonne}$ | **literature-based** | Commercial hazardous medical waste autoclave/incineration tipping fee range ($300–$500/t) in industrial benchmarks. |
| `syngas_yield_nm3_per_kg` | `2.2` | $\text{Nm}^3/\text{kg waste}$ | **estimated** | Mass balance average syngas yield derived from DWSIM flowsheet runs across polyolefin medical waste blends. |
| `electricity_tariff_inr_per_kwh` | `₹9.50` | $\text{₹ / kWh}$ | **scenario-based** | Commercial/industrial peak grid tariff in India for syngas power displacement credit. |
| `parasitic_power_plasma_kwh_per_kg` | `0.85` | $\text{kWh / kg}$ | **literature-based** | Plasma torch specific power consumption reported in Erdogan & Yilmazoglu 2021 (P01) and Zhou et al. 2024 (P05). |
| `parasitic_power_fb_kwh_per_kg` | `0.25` | $\text{kWh / kg}$ | **assumed** | Blower, compressor, steam generation, and mechanical feed handling electrical load for fluidized bed. |
| `syngas_power_conversion_eff` | `0.32` ($32\%$) | $\text{fraction}$ | **assumed** | Combined Heat & Power (CHP) / gas engine electrical conversion efficiency from raw syngas LHV. |

---

## 3. Status & Transparency Disclaimer

> [!NOTE]
> **Transparent Scenario Disclaimer:**  
> This techno-economic analysis is a **transparent, editable starting scenario**, not a final economic claim or certified bankable feasibility study. No number in this TEA should be interpreted as a measured site-specific fact. Users can customize capital costs, tipping fees, and electricity rates directly via the TEA interface.
