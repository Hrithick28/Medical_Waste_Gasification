# Stage 6: Digital Twin Architecture & Domain Boundaries

**Location:** `04_Digital_Twin\`  
**Module:** `digital_twin.py`  
**Core Model:** Trained Random Forest Regressors (`03_ML\model\rf_surrogate_model.joblib`)  
**Date:** 2026-10-03  

---

## 1. Overview & Purpose

The **Digital Twin** provides an automated, Python-based operational interface that predicts syngas composition ($\text{H}_2, \text{CO}, \text{CO}_2, \text{CH}_4$) and energy content ($\text{Syngas\_LHV}$) in real-time as a surrogate for full DWSIM thermodynamic flowsheet simulations.

---

## 2. API & Parameter Specification

```python
from digital_twin import run_digital_twin

result = run_digital_twin(
    feed_id='Feed_A',           # 'Feed_A' (MW-S1 plastic-rich) or 'Feed_B' (MW-S3 oxygen-rich)
    reactor_type='Plasma',       # 'Plasma' or 'Fluidized_Bed'
    temperature_c=1000.0,        # Operating temperature in °C
    er=0.25,                     # Equivalence Ratio (required for Plasma, ignored for Fluidized_Bed)
    steam_to_feed=None           # Steam/Feed mass ratio (required for Fluidized_Bed, ignored for Plasma)
)
```

### Return Dictionary Structure
- `status`: `'VALID'`, `'EXTRAPOLATION_WARNING'`, or `'INVALID_REGIME'`
- `in_domain`: `True` / `False`
- `warnings`: List of warning messages explaining any domain violation or ignored parameters
- `inputs`: Echo of parsed operational inputs
- `predictions`: Dict with `H2_pct`, `CO_pct`, `CO2_pct`, `CH4_pct` (vol% dry basis) and `Syngas_LHV` ($\text{MJ/Nm}^3$)

---

## 3. Strict Domain Verification & Boundary Rules

Per Section 18 of the project brief, the Digital Twin evaluates every operational query against the empirical training domain before generating predictions:

| Reactor Type | Parameter | Valid In-Domain Range | Behavior Outside Range |
|:---|:---|:---:|:---|
| **Plasma** | `Temperature_C` | $[700^\circ\text{C}, 1200^\circ\text{C}]$ | $T < 500^\circ\text{C}$: Flags `INVALID_REGIME` (citing VAL-07 non-thermal plasma breakdown).<br>$T \in [500^\circ\text{C}, 700^\circ\text{C})$ or $T > 1200^\circ\text{C}$: Flags `EXTRAPOLATION_WARNING`. |
| **Plasma** | `ER` | $[0.15, 0.35]$ | Flags `EXTRAPOLATION_WARNING` (`in_domain=False`). |
| **Plasma** | `Steam_to_Feed` | *N/A* | Parameter is ignored with an explanatory note. |
| **Fluidized Bed** | `Temperature_C` | $[900^\circ\text{C}, 1125^\circ\text{C}]$ | Flags `EXTRAPOLATION_WARNING` (`in_domain=False`). |
| **Fluidized Bed** | `Steam_to_Feed` | `1.33` only | Any ratio $\ne 1.33$ flags `EXTRAPOLATION_WARNING` (only single steam ratio was simulated). |
| **Fluidized Bed** | `ER` | *N/A* | Parameter is ignored with an explanatory note. |

---

## 4. Scientific Limitations & Epistemic Boundaries

> [!WARNING]
> ### Crucial Scientific Caveats:
> 1. **Simulation-Consistent Surrogate:**  
>    The Digital Twin predicts **DWSIM-consistent outputs**, not uncalibrated real-world physics. It inherits all assumptions and validation error bounds documented in Stage 3/4.
> 2. **Low-Temperature Plasma Invalidation (< 500°C):**  
>    Thermal equilibrium fails completely at low temperatures because plasma torches generate radical scission non-thermally (VAL-07 reports $>60\%\text{ H}_2$, whereas thermal equilibrium predicts $<0.5\%\text{ H}_2$). **Do not use this Digital Twin for $<500^\circ\text{C}$ plasma modeling**.
> 3. **Fluidized-Bed Calibration Scope:**  
>    Fluidized bed predictions reflect an empirical scale factor fitted against only 5 experimental data points from Qin et al. 2023 (VAL-08 to VAL-12) at $\text{Steam/Feed} = 1.33$. $\text{CO}_2$ and $\text{CH}_4$ in this regime remain uncalibrated raw equilibrium values.
> 4. **Status Statement:**  
>    "Predictions from this model are simulation-consistent estimates, not experimentally confirmed values."
