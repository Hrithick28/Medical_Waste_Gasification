# Machine Learning Surrogate Model Documentation (v2 — 5 Feeds, 300 Cases)

**Project:** 1D Hydrodynamic-Kinetic Modeling and TEA of Decentralized Medical Waste Gasification  
**Model Version:** v2 (Trained on `simulation_dataset_v2.csv`, 300 rows)  
**Date:** 2026-10-10  
**Framework:** Scikit-Learn `RandomForestRegressor`  
**Model Artifact:** `03_ML/model/rf_surrogate_model_v2.joblib`  
**Test Predictions:** `03_ML/model/test_predictions_v2.csv`  

---

## 1. Model Architecture & Training Methodology

- **Model Type:** 5 independent `RandomForestRegressor` models (one per target property).
- **Hyperparameters:** `n_estimators=200`, `random_state=42`, `criterion='squared_error'`, `bootstrap=True`.
- **Dataset Size:** 300 rows total (250 Plasma cases + 50 Fluidized Bed cases).
- **Train/Test Split:** 80% Train (240 rows) / 20% Test (60 rows), stratified by `Reactor_Type` (`random_state=42`).
- **Cross-Validation:** 5-Fold Stratified Cross-Validation across the entire 300-row dataset.

---

## 2. Feature Engineering (12 Input Features)

Structural zeros with explicit binary indicator columns (`Has_ER`, `Has_Steam`) are used to represent structural inapplicability (e.g. steam gasification has no oxidant ER; plasma gasification has no steam injection), rather than missing-value imputation.

| Index | Feature Name | Type | Description |
|---|---|---|---|
| 1 | `Temperature_C` | Float | Reactor operating temperature (°C) [700–1200 °C] |
| 2 | `Has_ER` | Binary (0/1) | 1 for Plasma gasification, 0 for Fluidized Bed |
| 3 | `ER` | Float | Equivalence ratio [0.15–0.35] (0.0 if `Has_ER=0`) |
| 4 | `Has_Steam` | Binary (0/1) | 1 for Fluidized Bed gasification, 0 for Plasma |
| 5 | `Steam_to_Feed` | Float | Steam-to-feed mass ratio [1.33] (0.0 if `Has_Steam=0`) |
| 6 | `Reactor_Fluidized_Bed` | Binary (0/1) | One-hot indicator for Fluidized Bed reactor |
| 7 | `Reactor_Plasma` | Binary (0/1) | One-hot indicator for Plasma gasifier |
| 8 | `Feed_Feed_MW-S1` | Binary (0/1) | One-hot indicator for Feed MW-S1 (P01 Sample 1) |
| 9 | `Feed_Feed_MW-S2` | Binary (0/1) | One-hot indicator for Feed MW-S2 (P01 Sample 2) |
| 10 | `Feed_Feed_MW-S3` | Binary (0/1) | One-hot indicator for Feed MW-S3 (P01 Sample 3) |
| 11 | `Feed_Feed_MW-S4` | Binary (0/1) | One-hot indicator for Feed MW-S4 (P02 CPMW, Si inert) |
| 12 | `Feed_Feed_MW-S5` | Binary (0/1) | One-hot indicator for Feed MW-S5 (P03 Consumables) |

---

## 3. Overall Performance Metrics (Test Set & 5-Fold CV)

| Target Property | Test R² | Test MAE | Test RMSE | 5-Fold CV R² | 5-Fold CV MAE | 5-Fold CV RMSE |
|---|---|---|---|---|---|---|
| **H₂ (vol%)** | 0.9934 | 0.3605 | 0.4947 | 0.9943 ± 0.0013 | 0.3356 ± 0.0410 | 0.4700 ± 0.0570 |
| **CO (vol%)** | 0.9900 | 0.7295 | 1.4142 | 0.9849 ± 0.0111 | 0.7458 ± 0.2750 | 1.5930 ± 0.7387 |
| **CO₂ (vol%)** | 0.9876 | 0.4317 | 0.7688 | 0.9866 ± 0.0064 | 0.4538 ± 0.0694 | 0.7213 ± 0.1395 |
| **CH₄ (vol%)** | 0.9892 | 0.1624 | 0.2074 | 0.9731 ± 0.0021 | 0.2264 ± 0.0154 | 0.3159 ± 0.0291 |
| **Syngas LHV (MJ/Nm³)** | 0.9826 | 0.1460 | 0.2000 | 0.9668 ± 0.0120 | 0.1762 ± 0.0372 | 0.2600 ± 0.0731 |

---

## 4. Disaggregated Performance Breakdown by Reactor Type

### A. Plasma / High-Temperature Gasification (Held-out Test N=50)
| Target Property | Test R² | Test MAE | Test RMSE |
|---|---|---|---|
| **H₂ (vol%)** | 0.9889 | 0.4033 | 0.5329 |
| **CO (vol%)** | 0.9840 | 0.4531 | 0.9980 |
| **CO₂ (vol%)** | 0.9857 | 0.3101 | 0.6436 |
| **CH₄ (vol%)** | 0.9919 | 0.1460 | 0.1853 |
| **Syngas LHV (MJ/Nm³)** | 0.9740 | 0.1172 | 0.1698 |

### B. Fluidized Bed Gasification (Held-out Test N=10)
| Target Property | Test R² | Test MAE | Test RMSE |
|---|---|---|---|
| **H₂ (vol%)** | 0.9085 | 0.1461 | 0.2205 |
| **CO (vol%)** | 0.9675 | 2.1116 | 2.6494 |
| **CO₂ (vol%)** | 0.9603 | 1.0401 | 1.2144 |
| **CH₄ (vol%)** | 0.9681 | 0.2443 | 0.2938 |
| **Syngas LHV (MJ/Nm³)** | 0.9675 | 0.2903 | 0.3097 |

---

## 5. Disaggregated Performance Breakdown by Feedstock

| Feedstock | Sample Size (Test N) | H₂ R² (MAE) | CO R² (MAE) | CO₂ R² (MAE) | CH₄ R² (MAE) | LHV R² (MAE) |
|---|---|---|---|---|---|---|
| **Feed_MW-S1** (P01 S1) | N=13 | 0.9612 (0.383) | 0.9974 (0.360) | 0.9822 (0.307) | 0.9940 (0.117) | 0.9849 (0.173) |
| **Feed_MW-S2** (P01 S2) | N=11 | 0.9961 (0.234) | 0.9932 (0.783) | 0.9969 (0.261) | 0.9895 (0.120) | 0.9878 (0.149) |
| **Feed_MW-S3** (P01 S3) | N=11 | 0.9957 (0.357) | 0.9717 (1.013) | 0.9816 (0.667) | 0.9879 (0.190) | 0.9115 (0.271) |
| **Feed_MW-S4** (P02 CPMW) | N=11 | 0.9873 (0.453) | 0.9715 (0.988) | 0.9482 (0.701) | 0.9716 (0.220) | 0.9903 (0.060) |
| **Feed_MW-S5** (P03 Blend) | N=14 | 0.9950 (0.369) | 0.9961 (0.605) | 0.9949 (0.285) | 0.9913 (0.170) | 0.9934 (0.088) |

---

## 6. Honest Limitations & Scientific Boundaries

1. **Equilibrium Surrogate, Not Reaction Kinetics:** The surrogate model interpolates equilibrium calculations and crude empirical calibration. It does not solve transport phenomena or finite-rate reaction kinetics.
2. **Empirical Calibration Scale Factors:** Fluidized Bed cases use empirical scale factors ($H_2 \times 0.398, CO \times 2.296$) derived from 5 points (VAL-08 to VAL-12). $CO_2$ and $CH_4$ remain uncalibrated.
3. **Fluidized Bed Sample Size:** Fluidized Bed test subset has $N=10$ cases. While improved from v1 ($N=4$), FB predictions carry higher uncertainty than Plasma ($N=50$).
4. **Exclusion of Low-Temperature Plasma (< 500 °C):** Thermal equilibrium fails in non-thermal plasma (VAL-07). Any prediction below 500 °C is flagged as `INVALID_REGIME`.
5. **Silicon Treatment in MW-S4:** 30 wt% Si is treated as inert filler (identical to Ash), excluded from Gibbs equilibrium.

---

## 7. Backwards Compatibility & Versioning

- **v1 Model (`rf_surrogate_model.joblib`):** Retained in `03_ML/model/` (trained on 120 rows, 2 feeds: Feed_A / Feed_B).
- **v2 Model (`rf_surrogate_model_v2.joblib`):** Recommended active model (trained on 300 rows, 5 feeds: MW-S1 through MW-S5).
