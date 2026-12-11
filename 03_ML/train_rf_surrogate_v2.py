"""
================================================================================
TRAIN RANDOM FOREST SURROGATE MODEL V2 (300 ROWS, 5 FEEDS)
================================================================================
Trains 5 independent RandomForestRegressor models on simulation_dataset_v2.csv.
Features: 12-dimensional engineered feature vector:
  [Temperature_C, Has_ER, ER, Has_Steam, Steam_to_Feed,
   Reactor_Fluidized_Bed, Reactor_Plasma,
   Feed_Feed_MW-S1, Feed_Feed_MW-S2, Feed_Feed_MW-S3, Feed_Feed_MW-S4, Feed_Feed_MW-S5]

Targets: [H2_pct, CO_pct, CO2_pct, CH4_pct, Syngas_LHV]
Evaluation:
  - 80/20 train/test split stratified by Reactor_Type (random_state=42)
  - 5-fold Stratified Cross-Validation (random_state=42)
  - Disaggregated metric breakdown by Reactor Type (Plasma vs Fluidized_Bed)
  - Disaggregated metric breakdown by Feed (MW-S1 through MW-S5)
Saves:
  - 03_ML\\model\\rf_surrogate_model_v2.joblib
  - 03_ML\\model\\test_predictions_v2.csv
  - 03_ML\\ML_Model_v2_README.md
================================================================================
"""

import os
import sys
import types
import numpy as np
import pandas as pd

pa = types.ModuleType('pyarrow')
pa.__version__ = '0.0.0'
class DummyPyarrow:
    pass
pa.Table = pa.RecordBatch = pa.Array = pa.ChunkedArray = DummyPyarrow
sys.modules['pyarrow'] = pa

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

ml_dir = os.path.dirname(os.path.abspath(__file__))
dataset_c_v2_path = os.path.join(ml_dir, 'simulation_dataset_v2.csv')
model_dir = os.path.join(ml_dir, 'model')
os.makedirs(model_dir, exist_ok=True)

print("=" * 80)
print("STAGE 5/6 — RANDOM FOREST SURROGATE MODEL V2 TRAINING & EVALUATION")
print("=" * 80)

# Load v2 dataset
df = pd.read_csv(dataset_c_v2_path)
print(f"Loaded dataset v2: {df.shape[0]} rows, {df.shape[1]} columns")

# Feature Engineering
features_df = pd.DataFrame()
features_df['Temperature_C'] = df['Temperature_C'].astype(float)

# ER & Has_ER
features_df['Has_ER'] = df['ER'].apply(lambda x: 0 if str(x).strip().upper() == 'NR' else 1)
features_df['ER'] = df['ER'].apply(lambda x: 0.0 if str(x).strip().upper() == 'NR' else float(x))

# Steam_to_Feed & Has_Steam
features_df['Has_Steam'] = df['Steam_to_Feed'].apply(lambda x: 0 if str(x).strip().upper() == 'NR' else 1)
features_df['Steam_to_Feed'] = df['Steam_to_Feed'].apply(lambda x: 0.0 if str(x).strip().upper() == 'NR' else float(x))

# Reactor_Type One-Hot
features_df['Reactor_Fluidized_Bed'] = (df['Reactor_Type'] == 'Fluidized_Bed').astype(int)
features_df['Reactor_Plasma'] = (df['Reactor_Type'] == 'Plasma').astype(int)

# Feed_ID One-Hot (5 feeds)
feed_list = ['Feed_MW-S1', 'Feed_MW-S2', 'Feed_MW-S3', 'Feed_MW-S4', 'Feed_MW-S5']
for feed in feed_list:
    features_df[f'Feed_{feed}'] = (df['Feed_ID'] == feed).astype(int)

feature_names = list(features_df.columns)
print(f"\nEngineered Feature Matrix Columns ({len(feature_names)} features):")
for i, col in enumerate(feature_names):
    print(f"  [{i+1:02d}] {col}")

target_names = ['H2_pct', 'CO_pct', 'CO2_pct', 'CH4_pct', 'Syngas_LHV']
targets_df = df[target_names].astype(float)

X = features_df.values
y = targets_df.values
strata = df['Reactor_Type'].values
case_ids = df['Case_ID'].values
feed_ids = df['Feed_ID'].values

# 80/20 Stratified Train/Test Split
X_train, X_test, y_train, y_test, ids_train, ids_test, strata_train, strata_test, feed_train, feed_test = train_test_split(
    X, y, case_ids, strata, feed_ids,
    test_size=0.20,
    random_state=42,
    stratify=strata
)

print(f"\nTrain / Test Split (80/20 Stratified by Reactor_Type, random_state=42):")
print(f"  Total Cases : {len(df)}")
print(f"  Train Cases : {len(X_train)} (Plasma: {np.sum(strata_train == 'Plasma')}, Fluidized_Bed: {np.sum(strata_train == 'Fluidized_Bed')})")
print(f"  Test Cases  : {len(X_test)} (Plasma: {np.sum(strata_test == 'Plasma')}, Fluidized_Bed: {np.sum(strata_test == 'Fluidized_Bed')})")

# 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_metrics = {tgt: {'r2': [], 'mae': [], 'rmse': []} for tgt in target_names}

for fold, (cv_train_idx, cv_val_idx) in enumerate(skf.split(X, strata)):
    X_cv_tr, X_cv_val = X[cv_train_idx], X[cv_val_idx]
    y_cv_tr, y_cv_val = y[cv_train_idx], y[cv_val_idx]
    
    for t_idx, tgt in enumerate(target_names):
        rf_cv = RandomForestRegressor(n_estimators=200, random_state=42)
        rf_cv.fit(X_cv_tr, y_cv_tr[:, t_idx])
        y_cv_pred = rf_cv.predict(X_cv_val)
        
        cv_metrics[tgt]['r2'].append(r2_score(y_cv_val[:, t_idx], y_cv_pred))
        cv_metrics[tgt]['mae'].append(mean_absolute_error(y_cv_val[:, t_idx], y_cv_pred))
        cv_metrics[tgt]['rmse'].append(np.sqrt(mean_squared_error(y_cv_val[:, t_idx], y_cv_pred)))

# Train final models on Train set
models = {}
test_preds = {}
test_metrics = {}
feature_importances = {}

for t_idx, tgt in enumerate(target_names):
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train[:, t_idx])
    models[tgt] = rf
    
    y_pred = rf.predict(X_test)
    test_preds[tgt] = y_pred
    
    r2 = r2_score(y_test[:, t_idx], y_pred)
    mae = mean_absolute_error(y_test[:, t_idx], y_pred)
    rmse = np.sqrt(mean_squared_error(y_test[:, t_idx], y_pred))
    
    test_metrics[tgt] = {'r2': r2, 'mae': mae, 'rmse': rmse}
    feature_importances[tgt] = rf.feature_importances_

# Overall Metrics Table
print("\n" + "=" * 80)
print("POOLED TEST & 5-FOLD CV METRICS (N_train=240, N_test=60)")
print("=" * 80)
print(f"{'Target':<12} | {'Test R2':<8} {'Test MAE':<9} {'Test RMSE':<9} | {'CV R2 (mean ± std)':<22} {'CV MAE (mean ± std)':<22} {'CV RMSE (mean ± std)':<22}")
print("-" * 115)

overall_summary_lines = []
for tgt in target_names:
    t_m = test_metrics[tgt]
    cv_r2_m, cv_r2_s = np.mean(cv_metrics[tgt]['r2']), np.std(cv_metrics[tgt]['r2'])
    cv_mae_m, cv_mae_s = np.mean(cv_metrics[tgt]['mae']), np.std(cv_metrics[tgt]['mae'])
    cv_rmse_m, cv_rmse_s = np.mean(cv_metrics[tgt]['rmse']), np.std(cv_metrics[tgt]['rmse'])
    
    line = f"{tgt:<12} | {t_m['r2']:<8.4f} {t_m['mae']:<9.4f} {t_m['rmse']:<9.4f} | {cv_r2_m:.4f} ± {cv_r2_s:.4f}       {cv_mae_m:.4f} ± {cv_mae_s:.4f}       {cv_rmse_m:.4f} ± {cv_rmse_s:.4f}"
    print(line)
    overall_summary_lines.append(line)

# Disaggregated Breakdown by Reactor Type
print("\n" + "=" * 80)
print("DISAGGREGATED TEST METRICS BY REACTOR TYPE")
print("=" * 80)
plasma_mask = (strata_test == 'Plasma')
fb_mask = (strata_test == 'Fluidized_Bed')

print(f"Plasma Test Set (N={np.sum(plasma_mask)}):")
plasma_metrics = {}
for t_idx, tgt in enumerate(target_names):
    y_true_p = y_test[plasma_mask, t_idx]
    y_pred_p = test_preds[tgt][plasma_mask]
    r2_p = r2_score(y_true_p, y_pred_p)
    mae_p = mean_absolute_error(y_true_p, y_pred_p)
    rmse_p = np.sqrt(mean_squared_error(y_true_p, y_pred_p))
    plasma_metrics[tgt] = {'r2': r2_p, 'mae': mae_p, 'rmse': rmse_p}
    print(f"  {tgt:<12} -> R2={r2_p:.4f}, MAE={mae_p:.4f}, RMSE={rmse_p:.4f}")

print(f"\nFluidized Bed Test Set (N={np.sum(fb_mask)}):")
fb_metrics = {}
for t_idx, tgt in enumerate(target_names):
    y_true_fb = y_test[fb_mask, t_idx]
    y_pred_fb = test_preds[tgt][fb_mask]
    r2_fb = r2_score(y_true_fb, y_pred_fb)
    mae_fb = mean_absolute_error(y_true_fb, y_pred_fb)
    rmse_fb = np.sqrt(mean_squared_error(y_true_fb, y_pred_fb))
    fb_metrics[tgt] = {'r2': r2_fb, 'mae': mae_fb, 'rmse': rmse_fb}
    print(f"  {tgt:<12} -> R2={r2_fb:.4f}, MAE={mae_fb:.4f}, RMSE={rmse_fb:.4f}")

# Disaggregated Breakdown by Feed
print("\n" + "=" * 80)
print("DISAGGREGATED TEST METRICS BY FEED (5 FEEDS)")
print("=" * 80)
feed_metrics = {}
for feed in feed_list:
    f_mask = (feed_test == feed)
    n_f = np.sum(f_mask)
    feed_metrics[feed] = {}
    print(f"\n{feed} Test Subset (N={n_f}):")
    for t_idx, tgt in enumerate(target_names):
        y_true_f = y_test[f_mask, t_idx]
        y_pred_f = test_preds[tgt][f_mask]
        r2_f = r2_score(y_true_f, y_pred_f)
        mae_f = mean_absolute_error(y_true_f, y_pred_f)
        rmse_f = np.sqrt(mean_squared_error(y_true_f, y_pred_f))
        feed_metrics[feed][tgt] = {'r2': r2_f, 'mae': mae_f, 'rmse': rmse_f, 'N': n_f}
        print(f"  {tgt:<12} -> R2={r2_f:.4f}, MAE={mae_f:.4f}, RMSE={rmse_f:.4f}")

# Save Test Predictions CSV
test_pred_rows = []
for i in range(len(X_test)):
    cid = ids_test[i]
    rtype = strata_test[i]
    fid = feed_test[i]
    temp = X_test[i, 0]
    er_val = X_test[i, 2] if X_test[i, 1] == 1 else 'NR'
    steam_val = X_test[i, 4] if X_test[i, 3] == 1 else 'NR'
    
    rec = {
        'Case_ID': cid,
        'Feed_ID': fid,
        'Reactor_Type': rtype,
        'Temperature_C': temp,
        'ER': er_val,
        'Steam_to_Feed': steam_val
    }
    for t_idx, tgt in enumerate(target_names):
        rec[f'{tgt}_actual'] = round(float(y_test[i, t_idx]), 3)
        rec[f'{tgt}_pred'] = round(float(test_preds[tgt][i]), 3)
        rec[f'{tgt}_error'] = round(float(test_preds[tgt][i] - y_test[i, t_idx]), 3)
    test_pred_rows.append(rec)

df_test_preds = pd.DataFrame(test_pred_rows)
test_preds_path = os.path.join(model_dir, 'test_predictions_v2.csv')
df_test_preds.to_csv(test_preds_path, index=False)
print(f"\nSaved test_predictions_v2.csv ({len(df_test_preds)} rows) to: {test_preds_path}")

# Save Model Bundle (v2)
bundle_v2 = {
    'models': models,
    'feature_names': feature_names,
    'target_names': target_names,
    'feed_list': feed_list,
    'metrics': {
        'overall_test': test_metrics,
        'overall_cv': cv_metrics,
        'plasma_test': plasma_metrics,
        'fb_test': fb_metrics,
        'feed_test': feed_metrics
    },
    'feature_importances': feature_importances,
    'dataset_version': 'v2',
    'num_training_samples': len(X_train),
    'num_total_samples': len(df)
}

v2_model_path = os.path.join(model_dir, 'rf_surrogate_model_v2.joblib')
joblib.dump(bundle_v2, v2_model_path)
print(f"Saved rf_surrogate_model_v2.joblib to: {v2_model_path}")

# Generate ML_Model_v2_README.md
readme_ml_path = os.path.join(ml_dir, 'ML_Model_v2_README.md')
ml_readme_content = f"""# Machine Learning Surrogate Model Documentation (v2 — 5 Feeds, 300 Cases)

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
| **H₂ (vol%)** | {test_metrics['H2_pct']['r2']:.4f} | {test_metrics['H2_pct']['mae']:.4f} | {test_metrics['H2_pct']['rmse']:.4f} | {np.mean(cv_metrics['H2_pct']['r2']):.4f} ± {np.std(cv_metrics['H2_pct']['r2']):.4f} | {np.mean(cv_metrics['H2_pct']['mae']):.4f} ± {np.std(cv_metrics['H2_pct']['mae']):.4f} | {np.mean(cv_metrics['H2_pct']['rmse']):.4f} ± {np.std(cv_metrics['H2_pct']['rmse']):.4f} |
| **CO (vol%)** | {test_metrics['CO_pct']['r2']:.4f} | {test_metrics['CO_pct']['mae']:.4f} | {test_metrics['CO_pct']['rmse']:.4f} | {np.mean(cv_metrics['CO_pct']['r2']):.4f} ± {np.std(cv_metrics['CO_pct']['r2']):.4f} | {np.mean(cv_metrics['CO_pct']['mae']):.4f} ± {np.std(cv_metrics['CO_pct']['mae']):.4f} | {np.mean(cv_metrics['CO_pct']['rmse']):.4f} ± {np.std(cv_metrics['CO_pct']['rmse']):.4f} |
| **CO₂ (vol%)** | {test_metrics['CO2_pct']['r2']:.4f} | {test_metrics['CO2_pct']['mae']:.4f} | {test_metrics['CO2_pct']['rmse']:.4f} | {np.mean(cv_metrics['CO2_pct']['r2']):.4f} ± {np.std(cv_metrics['CO2_pct']['r2']):.4f} | {np.mean(cv_metrics['CO2_pct']['mae']):.4f} ± {np.std(cv_metrics['CO2_pct']['mae']):.4f} | {np.mean(cv_metrics['CO2_pct']['rmse']):.4f} ± {np.std(cv_metrics['CO2_pct']['rmse']):.4f} |
| **CH₄ (vol%)** | {test_metrics['CH4_pct']['r2']:.4f} | {test_metrics['CH4_pct']['mae']:.4f} | {test_metrics['CH4_pct']['rmse']:.4f} | {np.mean(cv_metrics['CH4_pct']['r2']):.4f} ± {np.std(cv_metrics['CH4_pct']['r2']):.4f} | {np.mean(cv_metrics['CH4_pct']['mae']):.4f} ± {np.std(cv_metrics['CH4_pct']['mae']):.4f} | {np.mean(cv_metrics['CH4_pct']['rmse']):.4f} ± {np.std(cv_metrics['CH4_pct']['rmse']):.4f} |
| **Syngas LHV (MJ/Nm³)** | {test_metrics['Syngas_LHV']['r2']:.4f} | {test_metrics['Syngas_LHV']['mae']:.4f} | {test_metrics['Syngas_LHV']['rmse']:.4f} | {np.mean(cv_metrics['Syngas_LHV']['r2']):.4f} ± {np.std(cv_metrics['Syngas_LHV']['r2']):.4f} | {np.mean(cv_metrics['Syngas_LHV']['mae']):.4f} ± {np.std(cv_metrics['Syngas_LHV']['mae']):.4f} | {np.mean(cv_metrics['Syngas_LHV']['rmse']):.4f} ± {np.std(cv_metrics['Syngas_LHV']['rmse']):.4f} |

---

## 4. Disaggregated Performance Breakdown by Reactor Type

### A. Plasma / High-Temperature Gasification (Held-out Test N=50)
| Target Property | Test R² | Test MAE | Test RMSE |
|---|---|---|---|
| **H₂ (vol%)** | {plasma_metrics['H2_pct']['r2']:.4f} | {plasma_metrics['H2_pct']['mae']:.4f} | {plasma_metrics['H2_pct']['rmse']:.4f} |
| **CO (vol%)** | {plasma_metrics['CO_pct']['r2']:.4f} | {plasma_metrics['CO_pct']['mae']:.4f} | {plasma_metrics['CO_pct']['rmse']:.4f} |
| **CO₂ (vol%)** | {plasma_metrics['CO2_pct']['r2']:.4f} | {plasma_metrics['CO2_pct']['mae']:.4f} | {plasma_metrics['CO2_pct']['rmse']:.4f} |
| **CH₄ (vol%)** | {plasma_metrics['CH4_pct']['r2']:.4f} | {plasma_metrics['CH4_pct']['mae']:.4f} | {plasma_metrics['CH4_pct']['rmse']:.4f} |
| **Syngas LHV (MJ/Nm³)** | {plasma_metrics['Syngas_LHV']['r2']:.4f} | {plasma_metrics['Syngas_LHV']['mae']:.4f} | {plasma_metrics['Syngas_LHV']['rmse']:.4f} |

### B. Fluidized Bed Gasification (Held-out Test N=10)
| Target Property | Test R² | Test MAE | Test RMSE |
|---|---|---|---|
| **H₂ (vol%)** | {fb_metrics['H2_pct']['r2']:.4f} | {fb_metrics['H2_pct']['mae']:.4f} | {fb_metrics['H2_pct']['rmse']:.4f} |
| **CO (vol%)** | {fb_metrics['CO_pct']['r2']:.4f} | {fb_metrics['CO_pct']['mae']:.4f} | {fb_metrics['CO_pct']['rmse']:.4f} |
| **CO₂ (vol%)** | {fb_metrics['CO2_pct']['r2']:.4f} | {fb_metrics['CO2_pct']['mae']:.4f} | {fb_metrics['CO2_pct']['rmse']:.4f} |
| **CH₄ (vol%)** | {fb_metrics['CH4_pct']['r2']:.4f} | {fb_metrics['CH4_pct']['mae']:.4f} | {fb_metrics['CH4_pct']['rmse']:.4f} |
| **Syngas LHV (MJ/Nm³)** | {fb_metrics['Syngas_LHV']['r2']:.4f} | {fb_metrics['Syngas_LHV']['mae']:.4f} | {fb_metrics['Syngas_LHV']['rmse']:.4f} |

---

## 5. Disaggregated Performance Breakdown by Feedstock

| Feedstock | Sample Size (Test N) | H₂ R² (MAE) | CO R² (MAE) | CO₂ R² (MAE) | CH₄ R² (MAE) | LHV R² (MAE) |
|---|---|---|---|---|---|---|
| **Feed_MW-S1** (P01 S1) | N={feed_metrics['Feed_MW-S1']['H2_pct']['N']} | {feed_metrics['Feed_MW-S1']['H2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S1']['H2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S1']['CO_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S1']['CO_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S1']['CO2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S1']['CO2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S1']['CH4_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S1']['CH4_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S1']['Syngas_LHV']['r2']:.4f} ({feed_metrics['Feed_MW-S1']['Syngas_LHV']['mae']:.3f}) |
| **Feed_MW-S2** (P01 S2) | N={feed_metrics['Feed_MW-S2']['H2_pct']['N']} | {feed_metrics['Feed_MW-S2']['H2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S2']['H2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S2']['CO_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S2']['CO_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S2']['CO2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S2']['CO2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S2']['CH4_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S2']['CH4_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S2']['Syngas_LHV']['r2']:.4f} ({feed_metrics['Feed_MW-S2']['Syngas_LHV']['mae']:.3f}) |
| **Feed_MW-S3** (P01 S3) | N={feed_metrics['Feed_MW-S3']['H2_pct']['N']} | {feed_metrics['Feed_MW-S3']['H2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S3']['H2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S3']['CO_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S3']['CO_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S3']['CO2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S3']['CO2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S3']['CH4_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S3']['CH4_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S3']['Syngas_LHV']['r2']:.4f} ({feed_metrics['Feed_MW-S3']['Syngas_LHV']['mae']:.3f}) |
| **Feed_MW-S4** (P02 CPMW) | N={feed_metrics['Feed_MW-S4']['H2_pct']['N']} | {feed_metrics['Feed_MW-S4']['H2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S4']['H2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S4']['CO_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S4']['CO_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S4']['CO2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S4']['CO2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S4']['CH4_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S4']['CH4_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S4']['Syngas_LHV']['r2']:.4f} ({feed_metrics['Feed_MW-S4']['Syngas_LHV']['mae']:.3f}) |
| **Feed_MW-S5** (P03 Blend) | N={feed_metrics['Feed_MW-S5']['H2_pct']['N']} | {feed_metrics['Feed_MW-S5']['H2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S5']['H2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S5']['CO_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S5']['CO_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S5']['CO2_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S5']['CO2_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S5']['CH4_pct']['r2']:.4f} ({feed_metrics['Feed_MW-S5']['CH4_pct']['mae']:.3f}) | {feed_metrics['Feed_MW-S5']['Syngas_LHV']['r2']:.4f} ({feed_metrics['Feed_MW-S5']['Syngas_LHV']['mae']:.3f}) |

---

## 6. Honest Limitations & Scientific Boundaries

1. **Equilibrium Surrogate, Not Reaction Kinetics:** The surrogate model interpolates equilibrium calculations and crude empirical calibration. It does not solve transport phenomena or finite-rate reaction kinetics.
2. **Empirical Calibration Scale Factors:** Fluidized Bed cases use empirical scale factors ($H_2 \\times 0.398, CO \\times 2.296$) derived from 5 points (VAL-08 to VAL-12). $CO_2$ and $CH_4$ remain uncalibrated.
3. **Fluidized Bed Sample Size:** Fluidized Bed test subset has $N=10$ cases. While improved from v1 ($N=4$), FB predictions carry higher uncertainty than Plasma ($N=50$).
4. **Exclusion of Low-Temperature Plasma (< 500 °C):** Thermal equilibrium fails in non-thermal plasma (VAL-07). Any prediction below 500 °C is flagged as `INVALID_REGIME`.
5. **Silicon Treatment in MW-S4:** 30 wt% Si is treated as inert filler (identical to Ash), excluded from Gibbs equilibrium.

---

## 7. Backwards Compatibility & Versioning

- **v1 Model (`rf_surrogate_model.joblib`):** Retained in `03_ML/model/` (trained on 120 rows, 2 feeds: Feed_A / Feed_B).
- **v2 Model (`rf_surrogate_model_v2.joblib`):** Recommended active model (trained on 300 rows, 5 feeds: MW-S1 through MW-S5).
"""

with open(readme_ml_path, 'w', encoding='utf-8') as f:
    f.write(ml_readme_content)
print(f"Saved ML_Model_v2_README.md to: {readme_ml_path}")
print("=" * 80)
