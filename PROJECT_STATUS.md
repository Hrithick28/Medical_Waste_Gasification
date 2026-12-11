# Master Project Status: Decentralized Medical Waste Gasification

**Project:** 1D Hydrodynamic-Kinetic Modeling, Surrogate Machine Learning & Techno-Economic Analysis (TEA) of Decentralized Medical Waste Gasification  
**Last Updated:** 2026-10-10  
**Overall Status:** COMPLETE, FULLY AUDITED & VERIFIED  

---

## 1. Executive Summary & Version Architecture (v1 vs. v2)

This repository implements an end-to-end physics-based and data-driven modeling framework for decentralized healthcare waste gasification. All prior verified files (Stage 1 literature datasets, flowsheet files, v1 simulation dataset, v1 trained model, hydrodynamics results) have been strictly preserved.

### Dataset & Model Versioning Comparison

| Dimension | Version 1 (v1 — Retained for Baseline / Reference) | Version 2 (v2 — Current Active / Recommended) |
|---|---|---|
| **Feedstocks Simulated** | 2 feeds (`Feed_A` = MW-S1, `Feed_B` = MW-S3) | **5 independent feeds** (MW-S1, MW-S2, MW-S3, MW-S4, MW-S5) |
| **Silicon / Mineral Inert Handling** | N/A (feeds S1 and S3 had no reported Si) | **MW-S4 (30 wt% Si) treated as inert mineral/glass filler** (excluded from Gibbs equilibrium, identical to Ash) |
| **Simulation Dataset File** | `03_ML/simulation_dataset_v1.csv` (120 rows) | **`03_ML/simulation_dataset_v2.csv` (300 rows)** |
| **Plasma Simulation Grid** | 100 cases (2 feeds × 10 T [700–1200°C] × 5 ER [0.15–0.35]) | **250 cases** (5 feeds × 10 T [700–1200°C] × 5 ER [0.15–0.35]) |
| **Fluidized Bed Simulation Grid** | 20 cases (2 feeds × 10 T [900–1125°C], Steam=1.33) | **50 cases** (5 feeds × 10 T [900–1125°C], Steam=1.33) |
| **Equilibrium Convergence** | 100% (120/120 SUCCESS) | **100% (300/300 SUCCESS)** |
| **ML Model Architecture** | 5 × `RandomForestRegressor` ($N=200$, 9 features) | **5 × `RandomForestRegressor` ($N=200$, 12 features)** |
| **ML Model Artifact** | `03_ML/model/rf_surrogate_model.joblib` | **`03_ML/model/rf_surrogate_model_v2.joblib`** |
| **Prediction Uncertainty** | Point estimate only | **Ensemble tree spread ($\text{Mean} \pm 1\sigma$, P10, P90 percentile intervals)** |
| **Overall ML Test Accuracy** | $R^2 = 0.94 - 0.99$ | **$R^2 > 0.982$ for all 5 target properties** |

---

## 2. File Register: Current vs. Retained-for-Reference

```
Medical_Waste_Gasification/
│
├── 01_Dataset\02_Clean_Data\
│   ├── Medical_Waste_Verified_Stage1.xlsx     [CURRENT & READ-ONLY: 5 independent feeds + 12 validation points]
│   └── Representative_Feed.xlsx               [CURRENT & READ-ONLY: Feed A and Feed B compositions]
│
├── 02_DWSIM\
│   ├── Plasma_Gasification_EquilModel.dwxml    [CURRENT & READ-ONLY: Plasma Gibbs flowsheet]
│   └── FluidizedBed_Gasification_EquilModel.dwxml [CURRENT & READ-ONLY: Fluidized bed flowsheet]
│
├── 03_ML\
│   ├── simulation_dataset_v1.csv              [RETAINED: 120-row baseline dataset (2 feeds)]
│   ├── simulation_dataset_v2.csv              [CURRENT: 300-row expanded dataset (5 feeds)]
│   ├── generate_dataset_v2.py                 [CURRENT: Dataset generation script]
│   ├── train_rf_surrogate_v2.py               [CURRENT: ML retraining & disaggregated evaluation script]
│   ├── Dataset_C_README.txt                   [RETAINED: v1 dataset documentation]
│   ├── Dataset_C_v2_README.txt                [CURRENT: v2 dataset documentation]
│   ├── ML_Model_README.md                     [RETAINED: v1 model evaluation report]
│   ├── ML_Model_v2_README.md                  [CURRENT: v2 model evaluation report with 5-feed breakdown]
│   └── model\
│       ├── rf_surrogate_model.joblib          [RETAINED: v1 surrogate model bundle]
│       ├── rf_surrogate_model_v2.joblib       [CURRENT: v2 surrogate model bundle with 5 feeds]
│       ├── test_predictions.csv              [RETAINED: v1 test evaluations (24 cases)]
│       ├── test_predictions_v2.csv           [CURRENT: v2 test evaluations (60 cases)]
│       └── predict_example.py                 [CURRENT: Inference demo script]
│
├── 04_Digital_Twin\
│   ├── digital_twin.py                        [CURRENT: Inference core with ensemble tree spread & domain checks]
│   ├── optimizer.py                           [CURRENT: In-domain grid-search optimizer]
│   └── Digital_Twin_README.md                 [CURRENT: Digital Twin documentation]
│
├── 05_TEA\
│   ├── tea_calculations.py                    [CURRENT: INR-standardized TEA module (₹96.5 / USD)]
│   ├── scaling_calculator.py                  [CURRENT: Modular multi-unit deployment sizing calculator]
│   └── TEA_README.md                          [CURRENT: TEA assumptions register & methodology]
│
├── 06_Dashboard\
│   ├── app.py                                 [CURRENT: Complete Gradio UI with 7 tabs & custom styling]
│   ├── model\rf_surrogate_model_v2.joblib     [CURRENT: Local model copy for HF Spaces self-containment]
│   ├── requirements.txt                       [CURRENT: Pinned dependencies]
│   ├── README.md                              [CURRENT: HF Spaces configuration & front matter]
│   └── DEPLOY_INSTRUCTIONS.md                 [CURRENT: Deployment guide]
│
└── 07_Hydrodynamics\
    ├── Medical_Waste_Hydrodynamic_Model.m     [READ-ONLY: Interactive MATLAB script]
    ├── Medical_Waste_Hydrodynamic_Model_HeadlessRun.m [READ-ONLY: Headless MATLAB execution script]
    ├── Input_Sources_Log.xlsx                 [READ-ONLY: Provenance and run log]
    └── Results\                               [READ-ONLY: 3 Excel study files, 1 .mat, 7 PNG figures]
```

---

## 3. Full Feature Set in Gradio Dashboard (`06_Dashboard/app.py`)

The dashboard contains **7 functional tabs** accessible via standard browser or deployable to Hugging Face Spaces:

1. **🔥 Predict (Uncertainty-Enabled):**
   - Instant surrogate inference across 5 verified feeds (`Feed_MW-S1` to `Feed_MW-S5`).
   - Displays syngas composition ($\text{H}_2, \text{CO}, \text{CO}_2, \text{CH}_4$) and $\text{Syngas\_LHV}$ with **$\text{Mean} \pm 1\sigma$ ensemble spread** (e.g. $28.28\% \pm 0.22\%$).
   - Interactive Plotly chart with error bars.
   - Real-time domain validation alerts (`VALID`, `EXTRAPOLATION_WARNING`, `INVALID_REGIME` for plasma $<500^\circ\text{C}$).

2. **📊 Compare Feeds:**
   - Benchmark any two independent literature feeds side-by-side under identical operating conditions.
   - Visual grouped bar chart with error bars and color-coded delta indicators ($\Delta \text{H}_2, \Delta \text{CO}, \Delta \text{CO}_2, \Delta \text{CH}_4, \Delta \text{LHV}$).

3. **✅ Validation:**
   - Direct, transparent benchmark against 12 peer-reviewed experimental literature points (VAL-01 to VAL-12).
   - Real experimental-vs-model gaps shown honestly (including the low-temperature plasma regime failure at $350^\circ\text{C}$ per VAL-07).

4. **💰 TEA (Standardized in ₹ INR):**
   - Full techno-economic analysis with all values formatted in Indian Rupees (₹) with Lakhs & Crores formatting.
   - Dynamic CAPEX, fixed & parasitic OPEX, avoided disposal savings, syngas electricity revenues, net annual benefit, and simple payback period.
   - Every single financial card displays an explicit provenance badge (`literature-based`, `assumed`, `estimated`, `scenario-based`).

5. **🎯 Optimize (In-Domain Grid Search):**
   - Discovers optimal operating parameters strictly within the verified surrogate training envelope.
   - Supports 3 objectives: Maximize $\text{H}_2$ (vol%), Maximize Syngas LHV ($\text{MJ/Nm}^3$), or Minimize Syngas Cost ($\text{₹/MJ}$).
   - Displays optimal operating conditions with uncertainty spread, levelized syngas production cost, and top 5 candidate operating points table.
   - Includes transparent notice regarding surrogate grid-search methodology vs. real-world guarantees.

6. **🏥 Scale to Deployment (Modular Sizing Calculator):**
   - Computes multi-unit parallel reactor sizing ($\lceil \text{Daily Waste} / \text{Unit Capacity} \rceil$).
   - User-specified daily generation with 4 illustrative facility presets (Small Clinic $20\text{ kg/day}$, District Hospital $150\text{ kg/day}$, Regional Cluster $500\text{ kg/day}$, Medical College $1,500\text{ kg/day}$).
   - User-editable assumed per-unit capacity (default: $50\text{ kg/day}$, explicitly labeled as assumed).
   - Generates scaled single-module and total CAPEX, OPEX, tipping savings, power revenues, net benefit, and payback in ₹ INR.

7. **📥 Export:**
   - One-click generation and download of complete session records:
     - `session_export.csv`: Clean structured CSV with all inputs, predictions, uncertainties, and tagged TEA metrics.
     - `session_report.html`: Formatted, publication-ready summary report.

---

## 4. Provenance & Epistemic Badge Standard

- 📘 **LITERATURE DATA**: Verified experimental numbers from peer-reviewed literature (P01–P05).
- 📗 **DWSIM SIMULATION**: Multi-component Gibbs free energy minimization outputs.
- 📙 **ML PREDICTION (v2)**: Random Forest regression surrogate model outputs.
- 🟣 **ECONOMIC ASSUMPTION**: Documented financial scenario parameters (including documented exchange rate assumption of ₹96.5 / USD).
- 🎯 **OPTIMIZER RESULT**: In-domain mathematical optimum computed via grid search.
- 🏥 **SCALING ASSUMPTION**: Modular parallelization heuristics and discrete facility throughput assumptions.

---

*Academic simulation and research project.*
