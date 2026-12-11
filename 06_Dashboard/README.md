---
title: Medical Waste Gasification Dashboard
emoji: 🔥
colorFrom: teal
colorTo: yellow
sdk: gradio
sdk_version: 6.29.1
app_file: app.py
pinned: false
---

# Decentralized Medical Waste Gasification: Digital Twin & Techno-Economic Analysis (TEA)

An interactive scientific dashboard for **Decentralized Medical Waste Gasification**, featuring:

- **Digital Twin ML Surrogate (v2)**: Instant prediction of dry syngas composition ($\text{H}_2, \text{CO}, \text{CO}_2, \text{CH}_4$) and energy content ($\text{Syngas\_LHV}$) across plasma and fluidized bed gasification regimes with **ensemble tree spread uncertainty quantification ($\text{Mean} \pm 1\sigma$, P10/P90)**.
- **5 Verified Literature Feedstocks**: Evaluates all 5 independent experimental medical waste samples (MW-S1 polyolefin plastic, MW-S2 mixed rubber/plastic, MW-S3 cellulosic gauze, MW-S4 chemical-pharma with 30 wt% inert Si, MW-S5 consumable blend).
- **Strict Domain Verification**: Automated boundary checking with explicit error flags for unverified extrapolation and known-invalid low-temperature plasma chemistry ($<500^\circ\text{C}$).
- **Feedstock Comparison**: Side-by-side performance comparison and delta analysis across any two independent feeds under identical operating conditions.
- **Literature Validation Benchmark**: Transparent, unsoftened comparison against 12 published experimental validation points (VAL-01 to VAL-12).
- **Techno-Economic Analysis (TEA)**: Real-time calculation of CAPEX, OPEX, avoided tipping fee savings, gross electricity revenues, net annual benefit, and simple payback period standardized in **Indian Rupees (₹, INR)** with explicit assumption provenance badges.
- **🎯 In-Domain Operating Optimizer**: Grid-search optimizer identifying optimal gasification temperature and stoichiometry strictly within the verified surrogate training envelope for Maximum $\text{H}_2$, Maximum LHV, or Minimum Cost per MJ ($\text{₹/MJ}$).
- **🏥 Scale to Deployment Calculator**: Modular sizing calculator determining the required number of discrete parallel units (with user-editable assumed per-unit capacity, default $50\text{ kg/day}$) and scaled TEA financials for small clinics, district hospitals, and regional clusters.
- **📥 One-Click Data Export**: Download full session simulation records (CSV) and formatted HTML summary reports.

---

### Project Provenance & Data-Type Badges:
- 📘 **LITERATURE DATA**: Verified experimental data from registered peer-reviewed papers (P01–P05).
- 📗 **DWSIM SIMULATION**: Multi-component thermodynamic equilibrium flowsheet outputs (300 cases, 100% converged).
- 📙 **ML PREDICTION (v2)**: Trained Random Forest regression surrogate models ($R^2 > 0.98$ on held-out test sets).
- 🟣 **ECONOMIC ASSUMPTION**: Documented financial scenario parameters (including documented mid-market exchange rate assumption of ₹96.5 / USD).
- 🎯 **OPTIMIZER RESULT**: In-domain grid-search mathematical optimum across verified simulation parameters.
- 🏥 **SCALING ASSUMPTION**: Modular parallelization heuristics and discrete facility throughput assumptions.
