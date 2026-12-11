================================================================================
DATASET C — SIMULATION DATASET V1 (DWSIM / EQUILIBRIUM & CALIBRATED SWEEP)
================================================================================

Project: 1D Hydrodynamic-Kinetic Modeling and TEA of Decentralized Medical Waste Gasification
File: 03_ML\simulation_dataset_v1.csv
Date Generated: 2026-10-03
Stage: Stage 3/4 Output (DWSIM Process Simulation & Surrogate Training Dataset Generation)

1. TOTAL ROWS & COMPOSITION
---------------------------
Total rows in dataset: 120 cases
  - base_equilibrium cases: 100 cases (CASE-001 through CASE-100)
  - calibrated_restricted cases: 20 cases (CASE-101 through CASE-120)
  - Total Converged (SUCCESS): 120 / 120 (100.0%)
  - Total Failed (FAILED): 0

Feedstocks Used (from Representative_Feed.xlsx):
  - Feed A: MW-S1 (High-energy plastic-rich; C=81.81 wt%, H=12.17 wt%, O=5.76 wt%, LHV=42.65 MJ/kg)
  - Feed B: MW-S3 (Oxygen-rich cellulosic/gauze; C=48.99 wt%, H=7.20 wt%, O=43.52 wt%, LHV=15.57 MJ/kg)

2. SUBSET DEFINITIONS
---------------------
A. Subset 1 — Air/Plasma Gasification (CASE-001 to CASE-100):
   - Reactor Type: Plasma / High-temperature gasification
   - Model Type: base_equilibrium
   - Calibration Applied: None (raw Gibbs free energy minimization)
   - Conditions: 2 feeds × 10 temperatures (700–1200 °C) × 5 ERs (0.15–0.35)
   - Steam_to_Feed: NR
   - Gasifying Agent: Air/Plasma

B. Subset 2 — Fluidized Bed Gasification with Steam + Converter Gas (CASE-101 to CASE-120):
   - Reactor Type: Fluidized_Bed
   - Model Type: calibrated_restricted
   - Calibration Applied: H2 x0.398, CO x2.296 (empirical scale factors fitted against P04 VAL-08 to VAL-12)
   - Conditions: 2 feeds × 10 temperatures (900–1125 °C in 25 °C steps)
   - Steam_to_Feed: 1.33 m3/kg feed (fixed)
   - ER: NR
   - Gasifying Agent: Steam + Converter Gas (CO:CO2:N2 = 40:20:40 vol%)
   - Preserved Columns: Both raw outputs (H2_raw_pct, CO_raw_pct) and calibrated outputs (H2_pct, CO_pct) are recorded.

3. DEFINITION OF "calibrated_restricted" & ITS CRITICAL LIMITATIONS
-------------------------------------------------------------------
The "calibrated_restricted" model type applies a crude empirical scale factor fitted to only 5 experimental
data points (VAL-08 through VAL-12 from Qin et al. 2023, P04).
  - It is NOT a true reaction kinetic mechanism (e.g. Arrhenius rate expressions) and does not represent
    a fundamental kinetic solution.
  - Scale factors were fitted strictly for H2 and CO.
  - CO2 and CH4 in this subset remain raw thermodynamic equilibrium outputs and have NO calibration scaling applied.
    Consequently, CO2 and CH4 predictions in this subset are less reliable than H2 and CO.

4. EXCLUSION OF LOW-TEMPERATURE PLASMA REGIMES (< 500 °C)
---------------------------------------------------------
Plasma cases below ~500 °C (e.g. VAL-04 through VAL-07 from P03, ~350 °C) are EXCLUDED ENTIRELY from this dataset.
Validation against VAL-07 confirmed that thermal equilibrium cannot reproduce non-thermal electron-impact
radical dissociation chemistry (which produces >60% H2 at 350 °C, whereas thermal equilibrium yields <0.5% H2).
Equilibrium predictions in that regime are physically invalid and must not be used.

5. STAGE STATUS NOTICE
----------------------
This dataset represents the finalized output of Stage 3/4 (Simulation Dataset Generation).
NO machine learning surrogate models, Digital Twins, TEA, or Dashboards have been trained or constructed yet.

6. COLUMN STRUCTURE
-------------------
1. Case_ID: Unique case identifier (CASE-001 to CASE-120)
2. Feed_ID: Feed_A or Feed_B
3. Reactor_Type: Plasma or Fluidized_Bed
4. Temperature_C: Gasification temperature in °C
5. ER: Equivalence ratio (actual O2 / stoichiometric O2), or NR
6. Steam_to_Feed: Steam to feed mass ratio (1.33 for FB, NR for Plasma)
7. Gasifying_Agent: Air/Plasma or Steam+ConverterGas
8. H2_raw_pct: Raw uncalibrated equilibrium H2 mole/vol %
9. CO_raw_pct: Raw uncalibrated equilibrium CO mole/vol %
10. H2_pct: Final H2 mole/vol % (calibrated for FB, raw for Plasma)
11. CO_pct: Final CO mole/vol % (calibrated for FB, raw for Plasma)
12. CO2_pct: Final CO2 mole/vol % (uncalibrated raw equilibrium)
13. CH4_pct: Final CH4 mole/vol % (uncalibrated raw equilibrium)
14. N2_pct: Final N2 mole/vol %
15. Syngas_LHV: Syngas lower heating value in MJ/Nm3
16. Simulation_Status: SUCCESS or FAILED
17. Model_Type: base_equilibrium or calibrated_restricted
18. Calibration_Applied: Specific calibration applied or None
19. Notes: Operational details, analytical basis, and caveats
================================================================================
