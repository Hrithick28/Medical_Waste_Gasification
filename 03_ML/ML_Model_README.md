# Stage 5/6: Machine Learning Surrogate Model Documentation

**Project:** 1D Hydrodynamic-Kinetic Modeling and TEA of Decentralized Medical Waste Gasification  
**Location:** `03_ML\`  
**Date:** 2026-10-03  
**Model Architecture:** 5 Independent `RandomForestRegressor` models (one per target property)

---

## 1. Dataset & Train/Test Split

- **Dataset Source:** `03_ML\simulation_dataset_v1.csv`
- **Total Dataset Size:** $N = 120$ simulated cases
  - Plasma/Air Base-Equilibrium Cases: 100 rows
  - Fluidized-Bed Steam+ConverterGas Calibrated Cases: 20 rows
- **Split Ratio:** 80% Train ($N_{train} = 96$), 20% Test ($N_{test} = 24$)
- **Stratification:** Stratified by `Reactor_Type` (Plasma vs. Fluidized_Bed) to ensure balanced representation of both regimes in train and test partitions.
  - Train: 80 Plasma cases, 16 Fluidized Bed cases
  - Test: 20 Plasma cases, 4 Fluidized Bed cases
- **Random Seed:** `random_state = 42` (fixed and reproducible across split, cross-validation, and tree initialization)

---

## 2. Feature Engineering & Target Definitions

### Input Features ($X$, 9 Dimensions)
1. `Temperature_C` (numeric): Reactor operating temperature in °C.
2. `Has_ER` (binary): Indicator flag (1 if ER is applicable, 0 if structurally not applicable).
3. `ER` (numeric): Equivalence ratio (actual $\text{O}_2$ / stoichiometric $\text{O}_2$). For Fluidized Bed steam/converter gas cases, this is encoded as `0.0`.
4. `Has_Steam` (binary): Indicator flag (1 if steam gasification is active, 0 if air/plasma).
5. `Steam_to_Feed` (numeric): Steam-to-feed mass ratio. For Plasma cases, encoded as `0.0`.
6. `Reactor_Fluidized_Bed` (binary): One-hot encoding for Fluidized Bed reactor.
7. `Reactor_Plasma` (binary): One-hot encoding for Plasma reactor.
8. `Feed_Feed_A` (binary): One-hot encoding for MW-S1 (High-energy plastic-rich feed).
9. `Feed_Feed_B` (binary): One-hot encoding for MW-S3 (Oxygen-rich cellulosic feed).

> **Documentation on Structural Zero Encoding:**  
> For rows where a parameter does not exist physically (e.g. `ER` in steam/converter-gas fluidized bed, or `Steam_to_Feed` in dry air plasma), the numeric value is set to `0.0` and accompanied by an explicit binary presence indicator (`Has_ER`, `Has_Steam`). This is a **structural zero** (a genuine physical "not applicable") and is mathematically distinct from missing-value imputation.

### Target Properties ($y$, 5 Dimensions)
- `H2_pct`: Hydrogen concentration in dry syngas (vol%) — calibrated where applicable.
- `CO_pct`: Carbon monoxide concentration in dry syngas (vol%) — calibrated where applicable.
- `CO2_pct`: Carbon dioxide concentration in dry syngas (vol%) — raw equilibrium.
- `CH4_pct`: Methane concentration in dry syngas (vol%) — raw equilibrium.
- `Syngas_LHV`: Lower heating value of syngas ($\text{MJ/Nm}^3$).

*(Note: Raw columns `H2_raw_pct` and `CO_raw_pct` are excluded from model features and targets; they remain in the dataset strictly for provenance traceability).*

---

## 3. Evaluation Metrics

### Single Held-Out Test Set (20% Split, $N=24$) & 5-Fold Stratified Cross-Validation ($N=120$)

| Target Property | Test $R^2$ | Test MAE | Test RMSE | 5-Fold CV $R^2$ (mean ± std) | 5-Fold CV MAE (mean ± std) | 5-Fold CV RMSE (mean ± std) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`H2_pct`** | 0.9830 | 0.5657 vol% | 0.7634 vol% | 0.9871 ± 0.0022 | 0.5048 ± 0.1126 vol% | 0.6982 ± 0.1349 vol% |
| **`CO_pct`** | 0.9661 | 1.0574 vol% | 2.4774 vol% | 0.9495 ± 0.0306 | 1.3340 ± 0.4028 vol% | 2.6896 ± 0.9801 vol% |
| **`CO2_pct`** | 0.9927 | 0.4928 vol% | 0.6672 vol% | 0.9743 ± 0.0191 | 0.6240 ± 0.1653 vol% | 1.0208 ± 0.3718 vol% |
| **`CH4_pct`** | 0.9582 | 0.3269 vol% | 0.4154 vol% | 0.9435 ± 0.0336 | 0.3023 ± 0.0336 vol% | 0.4215 ± 0.0625 vol% |
| **`Syngas_LHV`** | 0.9188 | 0.2686 $\text{MJ/Nm}^3$ | 0.4072 $\text{MJ/Nm}^3$ | 0.9072 ± 0.0357 | 0.2705 ± 0.0515 $\text{MJ/Nm}^3$ | 0.4055 ± 0.0965 $\text{MJ/Nm}^3$ |

---

## 4. Ranked Feature Importances

### `H2_pct`
1. `Reactor_Fluidized_Bed` / `Reactor_Plasma` (7.85% / 6.12%)
2. `Has_Steam` / `Steam_to_Feed` (8.82% / 8.81%)
3. `Temperature_C` (13.54%)
4. `ER` / `Has_ER` (46.77% / 6.70%)
5. `Feed_Feed_A` / `Feed_Feed_B` (0.71% / 0.67%)

### `CO_pct`
1. `Temperature_C` (40.89%)
2. `Reactor_Fluidized_Bed` / `Reactor_Plasma` (13.42% / 5.74%)
3. `ER` / `Has_ER` (6.32% / 3.12%)
4. `Feed_Feed_A` / `Feed_Feed_B` (1.82% / 1.48%)

### `CO2_pct`
1. `Feed_Feed_A` / `Feed_Feed_B` (17.58% / 17.95%)
2. `Reactor_Fluidized_Bed` / `Reactor_Plasma` (5.91% / 3.29%)
3. `Temperature_C` (31.66%)
4. `ER` (7.03%)

### `CH4_pct`
1. `Temperature_C` (66.11%)
2. `ER` (27.31%)
3. `Feed_Feed_A` / `Feed_Feed_B` (2.24% / 2.26%)
4. `Reactor_Fluidized_Bed` (0.48%)

### `Syngas_LHV`
1. `ER` (66.66%)
2. `Temperature_C` (22.74%)
3. `Reactor_Fluidized_Bed` (0.77%)
4. `Feed_Feed_A` / `Feed_Feed_B` (3.10% / 3.16%)

---

## 5. Critical Honest Limitations & Uncertainty Bounds

> [!WARNING]
> ### Rigorous Scientific Limitations — Read Before Using Downstream
> 
> 1. **Surrogate Nature vs. Physical Ground Truth:**  
>    This Random Forest model learns to reproduce **DWSIM simulation outputs**, not experimental reality directly. Its accuracy ceiling is fundamentally bounded by the DWSIM thermodynamic models on record:
>    - **High-Temperature Plasma Cases ($\ge 900^\circ\text{C}$):** Literature validation (VAL-01 to VAL-03) exhibited discrepancy ranges of roughly $2$ to $13$ absolute percentage points on $\text{H}_2$ and $\text{CO}$ versus experimental measurements.
>    - **Low-Temperature Plasma Gasification ($< 500^\circ\text{C}$):** Thermal equilibrium completely fails at low temperatures (VAL-07 reports $62.6\text{ vol}\%\text{ H}_2$ at $\sim 350^\circ\text{C}$, whereas thermal equilibrium predicts $<0.5\%\text{ H}_2$ due to methanation). **Do NOT use this surrogate model for low-temperature plasma regimes ($<500^\circ\text{C}$)**.
>    - **Fluidized Bed Steam/Converter Gas Cases:** Rest upon an empirical approach-to-equilibrium scaling factor fitted to only 5 experimental data points (VAL-08 to VAL-12 from P04). Furthermore, $\text{CO}_2$ and $\text{CH}_4$ in this subset were left uncalibrated and carry higher uncertainty.
>
> 2. **Small Dataset Uncertainty ($N=120$):**  
>    An $N=120$ training set across multi-target regressions entails non-negligible cross-validation variance. The cross-validation standard deviations reported above must be interpreted as real epistemic uncertainty, not numerical formality.
>
> 3. **Validation Statement:**  
>    **"Predictions from this model are not validated against independent experimental data beyond what DWSIM itself was validated against. Treat Digital Twin outputs built on this surrogate as simulation-consistent estimates, not experimentally confirmed values."**

---

## 6. Artifact Files

- Model bundle: `03_ML\model\rf_surrogate_model.joblib`
- Test predictions table: `03_ML\model\test_predictions.csv`
- Inference script: `03_ML\model\predict_example.py`


---

## 7. Reactor-Type Breakdown of Test-Set Metrics (Part 0 Disaggregation)

To avoid masking sub-regime accuracy differences behind pooled metrics, the single held-out test set ($N=24$) is disaggregated below by reactor type:

### Plasma Regimes ($N_{test} = 20$ cases, air gasification sweep)

| Target Property | Test $R^2$ | Test MAE | Test RMSE |
|:---|:---:|:---:|:---:|
| **`H2_pct`** | 0.9671 | 0.6383 vol% | 0.8244 vol% |
| **`CO_pct`** | 0.9942 | 0.3468 vol% | 0.5518 vol% |
| **`CO2_pct`** | 0.9947 | 0.4239 vol% | 0.5154 vol% |
| **`CH4_pct`** | 0.9768 | 0.2721 vol% | 0.3319 vol% |
| **`Syngas_LHV`** | 0.9270 | 0.1833 $\text{MJ/Nm}^3$ | 0.2487 $\text{MJ/Nm}^3$ |

### Fluidized-Bed Regimes ($N_{test} = 4$ cases, steam + converter gas)

| Target Property | Test $R^2$ | Test MAE | Test RMSE |
|:---|:---:|:---:|:---:|
| **`H2_pct`** | 0.9355 | 0.2026 vol% | 0.3128 vol% |
| **`CO_pct`** | 0.7636 | 4.6106 vol% | 5.9416 vol% |
| **`CO2_pct`** | 0.9749 | 0.8374 vol% | 1.1587 vol% |
| **`CH4_pct`** | 0.5259 | 0.6009 vol% | 0.6959 vol% |
| **`Syngas_LHV`** | 0.7583 | 0.6947 $\text{MJ/Nm}^3$ | 0.8281 $\text{MJ/Nm}^3$ |

> [!CAUTION]
> **Sub-Sample Reliability Warning:**  
> The Fluidized Bed test partition contains only $N=4$ sample points. While the numerical errors appear small, **$N=4$ is too small for a statistically robust accuracy estimate**. Fluidized Bed predictions carry substantially greater structural uncertainty than suggested by the pooled metrics, particularly because only one steam ratio ($\text{Steam/Feed} = 1.33$) was simulated and calibrated.
