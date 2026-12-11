# Stage 8: Interactive Medical Waste Gasification Dashboard

**Location:** `06_Dashboard\`  
**Application Entrypoint:** `app.py`  
**Framework:** Gradio  
**Date:** 2026-10-10  

---

## 1. Overview

The **Dashboard** provides an interactive graphical interface that integrates:
1. **Feedstock Selection:** MW-S1 (Plastic-rich Feed A) vs. MW-S3 (Oxygen-rich Feed B) with elemental and heating value profiles.
2. **Operational Controls:** Real-time sliders for temperature (400–1300 °C), equivalence ratio (0.10–0.45), or steam/feed ratio.
3. **Digital Twin Syngas Prediction:** Calls `04_Digital_Twin\digital_twin.py` to evaluate the 5-target Random Forest surrogate model with real-time domain verification and error flags.
4. **Interactive Syngas Charts:** Bar charts and tabulated dry syngas composition ($\text{H}_2, \text{CO}, \text{CO}_2, \text{CH}_4, \text{N}_2$).
5. **Literature Validation Benchmarks:** Direct side-by-side display of the 12 registered experimental validation points (VAL-01 through VAL-12) and their documented DWSIM error ranges.
6. **Techno-Economic Analysis (TEA):** Computes CAPEX, OPEX, avoided disposal revenue, energy value, net benefit, and simple payback.
7. **Provenance Badges:** Clear visual tags distinguishing:
   - `<span class="badge-lit">LITERATURE DATA</span>`
   - `<span class="badge-dwsim">DWSIM SIMULATION</span>`
   - `<span class="badge-ml">ML SURROGATE</span>`
   - `<span class="badge-econ">ECONOMIC ASSUMPTION</span>`
8. **Data Export:** Instant one-click CSV export of session inputs and calculated predictions.

---

## 2. How to Run the Dashboard Locally

To launch the dashboard on your local machine:

1. Open PowerShell or a command prompt.
2. Navigate to the dashboard directory:
   ```bash
   cd 06_Dashboard
   ```
3. Run the Gradio application:
   ```bash
   python app.py
   ```
4. Open the displayed local URL in your web browser (typically `http://127.0.0.1:7860`).

---

## 3. Architecture & File Structure

```text
06_Dashboard/
├── app.py                # Main Streamlit dashboard script
└── Dashboard_README.md   # Documentation and run instructions
```
