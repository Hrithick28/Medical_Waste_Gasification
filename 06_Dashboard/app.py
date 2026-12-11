"""
================================================================================
DECENTRALIZED MEDICAL WASTE GASIFICATION: DIGITAL TWIN & TEA DASHBOARD (v2)
================================================================================
Gradio Web Application for Real-Time Surrogate Prediction with Uncertainty Bands,
5-Feed Comparison Benchmarks, Literature Validation (VAL-01 to VAL-12),
Techno-Economic Analysis in INR (₹), In-Domain Operating Optimizer,
and Decentralized Modular Deployment Scaling Calculator.

Deployable directly to Hugging Face Spaces.
================================================================================
"""

import os
import sys
import time
import types
import math
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile

# Safe mock for pyarrow DLL on Windows environments
if 'pyarrow' not in sys.modules:
    pa = types.ModuleType('pyarrow')
    pa.__version__ = '0.0.0'
    class DummyPyarrow:
        pass
    pa.Table = pa.RecordBatch = pa.Array = pa.ChunkedArray = DummyPyarrow
    sys.modules['pyarrow'] = pa

import joblib
import plotly.graph_objects as go
import plotly.express as px
import gradio as gr

# Setup relative paths for local execution and Hugging Face Spaces compatibility
BASE_DIR = Path(__file__).resolve().parent

# Check local modules or parent directory modules
if (BASE_DIR / 'digital_twin.py').exists():
    sys.path.insert(0, str(BASE_DIR))
else:
    sys.path.insert(0, str(BASE_DIR.parent / '04_Digital_Twin'))
    sys.path.insert(0, str(BASE_DIR.parent / '05_TEA'))

# Locate Model Bundle (v2 preferred, v1 fallback)
MODEL_PATH = BASE_DIR / 'model' / 'rf_surrogate_model_v2.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR.parent / '03_ML' / 'model' / 'rf_surrogate_model_v2.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / 'model' / 'rf_surrogate_model.joblib'
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR.parent / '03_ML' / 'model' / 'rf_surrogate_model.joblib'

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Surrogate model not found at {MODEL_PATH}")

# Load ML Surrogate Bundle
_BUNDLE = joblib.load(str(MODEL_PATH))
_MODELS = _BUNDLE['models']
_TARGET_NAMES = _BUNDLE['target_names']
_FEATURE_NAMES = _BUNDLE['feature_names']
_FEED_LIST = _BUNDLE.get('feed_list', ['Feed_MW-S1', 'Feed_MW-S2', 'Feed_MW-S3', 'Feed_MW-S4', 'Feed_MW-S5'])

# Feed Choices & Labels
FEED_CHOICES = [
    ("Feed MW-S1 (P01 S1: Polyolefin Plastic, 42.65 MJ/kg)", "Feed_MW-S1"),
    ("Feed MW-S2 (P01 S2: Mixed Plastic/Rubber, 29.12 MJ/kg)", "Feed_MW-S2"),
    ("Feed MW-S3 (P01 S3: Cellulosic Gauze, 15.57 MJ/kg)", "Feed_MW-S3"),
    ("Feed MW-S4 (P02 CPMW: Chemical-Pharma 30% Si, 5.20 MJ/kg)", "Feed_MW-S4"),
    ("Feed MW-S5 (P03 Blend: Hospital Consumables, 28.90 MJ/kg)", "Feed_MW-S5")
]

FEED_MAP = {
    'Feed_A': 'Feed_MW-S1',
    'Feed_B': 'Feed_MW-S3',
    'Feed_MW-S1': 'Feed_MW-S1',
    'Feed_MW-S2': 'Feed_MW-S2',
    'Feed_MW-S3': 'Feed_MW-S3',
    'Feed_MW-S4': 'Feed_MW-S4',
    'Feed_MW-S5': 'Feed_MW-S5',
}

# Exchange Rate & TEA Defaults
USD_TO_INR_RATE = 96.5  # Approximate mid-market rate as of late July 2026 — documented assumption.


def format_inr(number: float) -> str:
    """Formats numeric values into Indian numbering (Lakhs & Crores)."""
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

def apply_dark_plot_style(fig):
    """High-contrast plot styling: solid dark card, light text (readable in light and dark mode)."""
    fig.update_layout(
        paper_bgcolor='#1e293b',
        plot_bgcolor='#1e293b',
        font=dict(family="Inter, sans-serif", color='#e2e8f0'),
        title_font=dict(family="Inter, sans-serif", size=15, color='#f8fafc'),
        legend=dict(font=dict(color='#e2e8f0')),
    )
    fig.update_xaxes(
        tickfont=dict(color='#e2e8f0'), title_font=dict(color='#f1f5f9'),
        gridcolor='rgba(0,0,0,0)', linecolor='#94a3b8'
    )
    fig.update_yaxes(
        tickfont=dict(color='#e2e8f0'), title_font=dict(color='#f1f5f9'),
        gridcolor='rgba(148,163,184,0.25)', linecolor='#94a3b8', zerolinecolor='#94a3b8'
    )
    fig.update_traces(textfont=dict(color='#ffffff'), selector=dict(type='bar'))
    return fig


# ------------------------------------------------------------------------------
# CORE DIGITAL TWIN INFERENCE WITH UNCERTAINTY QUANTIFICATION
# ------------------------------------------------------------------------------
def predict_syngas(feed_id: str, reactor_type: str, temperature_c: float, er: float = None, steam_to_feed: float = None):
    """Executes surrogate prediction with domain verification and tree spread uncertainty."""
    canonical_feed = FEED_MAP.get(feed_id, feed_id)
    temperature_c = float(temperature_c)
    warnings = []
    in_domain = True
    status = 'VALID'

    if reactor_type == 'Plasma':
        er_val = float(er) if er is not None else 0.25
        steam_val = 0.0
        has_er = 1
        has_steam = 0
        rf_fb = 0
        rf_plasma = 1

        if temperature_c < 500.0:
            status = 'INVALID_REGIME'
            in_domain = False
            warnings.append(
                f"Critical Error: Temperature {temperature_c:.1f}°C is below 500°C. "
                "Per literature validation VAL-07 (P03, ~350°C), thermal equilibrium cannot predict "
                "non-thermal plasma dissociation chemistry (which produces >60% H₂, vs <0.5% predicted). "
                "This surrogate model CANNOT be used in this low-temperature plasma regime."
            )
        elif temperature_c < 700.0 or temperature_c > 1200.0:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"Temperature {temperature_c:.1f}°C is outside the verified training domain [700°C, 1200°C]. "
                "Predictions represent mathematical extrapolation and carry high uncertainty."
            )

        if er_val < 0.15 or er_val > 0.35:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"Equivalence Ratio (ER) {er_val:.2f} is outside the verified training domain [0.15, 0.35]."
            )

    else:  # Fluidized_Bed
        er_val = 0.0
        steam_val = float(steam_to_feed) if steam_to_feed is not None else 1.33
        has_er = 0
        has_steam = 1
        rf_fb = 1
        rf_plasma = 0

        if temperature_c < 900.0 or temperature_c > 1125.0:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"Temperature {temperature_c:.1f}°C is outside the calibrated training domain [900°C, 1125°C]."
            )

        if abs(steam_val - 1.33) > 1e-3:
            in_domain = False
            status = 'EXTRAPOLATION_WARNING'
            warnings.append(
                f"Steam-to-Feed ratio {steam_val:.2f} differs from the single calibrated ratio (1.33 m³/kg). "
                "Dataset C contains only single-steam fluidized bed runs."
            )

    # Assemble feature vector matching model feature names
    if len(_FEATURE_NAMES) == 12:
        feed_flags = [1 if canonical_feed == f else 0 for f in _FEED_LIST]
        feat_vector = np.array([[
            temperature_c,
            has_er,
            er_val,
            has_steam,
            steam_val,
            rf_fb,
            rf_plasma
        ] + feed_flags], dtype=float)
    else:
        # Fallback for 9-feature v1 model
        feed_a = 1 if canonical_feed in ['Feed_A', 'Feed_MW-S1'] else 0
        feed_b = 1 if canonical_feed in ['Feed_B', 'Feed_MW-S3'] else 0
        feat_vector = np.array([[
            temperature_c,
            has_er,
            er_val,
            has_steam,
            steam_val,
            rf_fb,
            rf_plasma,
            feed_a,
            feed_b
        ]], dtype=float)

    preds = {}
    uncertainty = {}

    for tgt in _TARGET_NAMES:
        model = _MODELS[tgt]
        tree_preds = np.array([tree.predict(feat_vector)[0] for tree in model.estimators_])
        point_mean = float(np.mean(tree_preds))
        std_val = float(np.std(tree_preds))
        p10_val = float(np.percentile(tree_preds, 10))
        p90_val = float(np.percentile(tree_preds, 90))

        preds[tgt] = round(point_mean, 2)
        uncertainty[tgt] = {
            'std': round(std_val, 2),
            'p10': round(p10_val, 2),
            'p90': round(p90_val, 2),
            'formatted': f"{point_mean:.2f} ± {std_val:.2f}"
        }

    return {
        'status': status,
        'in_domain': in_domain,
        'warnings': warnings,
        'predictions': preds,
        'uncertainty': uncertainty
    }


# ------------------------------------------------------------------------------
# CORE TEA CALCULATION (Self-contained INR)
# ------------------------------------------------------------------------------
def compute_tea_inr(feed_id, reactor_type, temperature_c, er, steam_to_feed, capacity_tpd=10.0, tipping_fee_inr=33775.0):
    dt_res = predict_syngas(feed_id, reactor_type, temperature_c, er, steam_to_feed)
    preds = dt_res['predictions']
    lhv = preds['Syngas_LHV']

    annual_days = 330.0
    annual_tonnes = capacity_tpd * annual_days
    annual_kg = annual_tonnes * 1000.0

    # CAPEX
    if reactor_type == 'Plasma':
        unit_capex_usd = 450000.0
        unit_capex_tag = "literature-based"
        parasitic_kwh_kg = 0.85
    else:
        unit_capex_usd = 320000.0
        unit_capex_tag = "literature-based"
        parasitic_kwh_kg = 0.25

    total_capex_inr = capacity_tpd * unit_capex_usd * USD_TO_INR_RATE

    # OPEX
    base_opex_inr = total_capex_inr * 0.08  # 8% assumed
    elec_rate_inr = 9.50  # ₹9.50/kWh scenario-based
    parasitic_elec_cost_inr = (annual_kg * parasitic_kwh_kg) * elec_rate_inr
    total_opex_inr = base_opex_inr + parasitic_elec_cost_inr

    # Revenues
    tipping_savings_inr = annual_tonnes * tipping_fee_inr
    syngas_yield_nm3_kg = 2.2  # estimated
    annual_syngas_nm3 = annual_kg * syngas_yield_nm3_kg
    annual_thermal_mj = annual_syngas_nm3 * lhv
    annual_elec_kwh = (annual_thermal_mj / 3.6) * 0.32  # 32% efficiency assumed
    energy_rev_inr = annual_elec_kwh * elec_rate_inr

    gross_rev_inr = tipping_savings_inr + energy_rev_inr
    net_benefit_inr = gross_rev_inr - total_opex_inr

    if net_benefit_inr > 0:
        payback_years = round(total_capex_inr / net_benefit_inr, 2)
    else:
        payback_years = "No Payback (< 0)"

    return {
        'dt_res': dt_res,
        'capex_inr': total_capex_inr,
        'capex_tag': unit_capex_tag,
        'opex_inr': total_opex_inr,
        'opex_tag': 'estimated',
        'savings_inr': tipping_savings_inr,
        'savings_tag': 'literature-based',
        'energy_inr': energy_rev_inr,
        'energy_tag': 'estimated',
        'net_benefit_inr': net_benefit_inr,
        'net_tag': 'estimated',
        'payback': payback_years,
        'payback_tag': 'estimated'
    }


# ------------------------------------------------------------------------------
# UI EVENT HANDLERS & CHART GENERATORS
# ------------------------------------------------------------------------------
def update_reactor_controls(reactor_type):
    if reactor_type == 'Plasma':
        return (
            gr.update(minimum=400.0, maximum=1300.0, value=1000.0, step=25.0, label="🌡️ Reactor Operating Temperature (°C) [Plasma Valid: 700–1200]"),
            gr.update(visible=True, value=0.25),
            gr.update(visible=False, value=1.33)
        )
    else:
        return (
            gr.update(minimum=850.0, maximum=1200.0, value=1000.0, step=25.0, label="🌡️ Reactor Operating Temperature (°C) [FB Valid: 900–1125]"),
            gr.update(visible=False, value=0.25),
            gr.update(visible=True, value=1.33)
        )


def generate_predict_tab(feed_id, reactor_type, temperature, er, steam_to_feed, progress=gr.Progress()):
    if progress is not None:
        progress(0.3, desc="Evaluating Surrogate Boundary...")
        progress(0.7, desc="Executing Random Forest Ensemble Trees...")

    res = predict_syngas(feed_id, reactor_type, temperature, er, steam_to_feed)
    preds = res['predictions']
    unc = res['uncertainty']
    status = res['status']
    warnings = res['warnings']

    # Domain Alert Banner HTML
    if status == 'INVALID_REGIME':
        banner_html = f"""
        <div class="alert-banner alert-error">
            <div class="alert-header">
                <span class="alert-icon">🚨</span>
                <span class="alert-title">CRITICAL ERROR: Known Invalid Operating Regime</span>
            </div>
            <div class="alert-body">{warnings[0]}</div>
        </div>
        """
    elif status == 'EXTRAPOLATION_WARNING':
        w_text = "<br>• ".join([""] + warnings)
        banner_html = f"""
        <div class="alert-banner alert-warning">
            <div class="alert-header">
                <span class="alert-icon">⚠️</span>
                <span class="alert-title">EXTRAPOLATION WARNING: Outside Verified Training Domain</span>
            </div>
            <div class="alert-body">{w_text}</div>
        </div>
        """
    else:
        banner_html = """
        <div class="alert-banner alert-success">
            <div class="alert-header">
                <span class="alert-icon">✅</span>
                <span class="alert-title">WITHIN SIMULATED DOMAIN</span>
            </div>
            <div class="alert-body">Operational parameters are fully within the verified DWSIM simulation grid (v2 model).</div>
        </div>
        """

    # Plotly Bar Chart with Error Bars (Uncertainty Spread)
    labels = ['H₂ (Hydrogen)', 'CO (Carbon Monoxide)', 'CO₂ (Carbon Dioxide)', 'CH₄ (Methane)']
    values = [preds['H2_pct'], preds['CO_pct'], preds['CO2_pct'], preds['CH4_pct']]
    errors = [unc['H2_pct']['std'], unc['CO_pct']['std'], unc['CO2_pct']['std'], unc['CH4_pct']['std']]
    colors = ['#00897b', '#0288d1', '#f57f17', '#e64a19']

    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=values,
            error_y=dict(type='data', array=errors, visible=True, color='#f1f5f9', thickness=2, width=6),
            marker_color=colors,
            text=[f"{v:.2f}%<br>(±{e:.2f})" for v, e in zip(values, errors)],
            textposition='auto',
            textfont=dict(family="Inter, sans-serif", size=12)
        )
    ])
    fig.update_layout(
        title=dict(
            text=f"<b>Predicted Syngas Composition with Ensemble Spread (±1σ)</b> ({reactor_type}, {temperature:.0f}°C)",
            font=dict(family="Inter, sans-serif", size=15, color="#0f172a")
        ),
        yaxis=dict(title="Concentration (vol% dry)", gridcolor="#e2e8f0"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif", size=12, color="#475569"),
        margin=dict(t=50, b=20, l=40, r=20),
        height=420
    )
    fig = apply_dark_plot_style(fig)

    if progress is not None:
        progress(1.0, desc="Done")

    return (
        banner_html,
        fig,
        f"{preds['H2_pct']:.2f}% ± {unc['H2_pct']['std']:.2f}%",
        f"{preds['CO_pct']:.2f}% ± {unc['CO_pct']['std']:.2f}%",
        f"{preds['CO2_pct']:.2f}% ± {unc['CO2_pct']['std']:.2f}%",
        f"{preds['CH4_pct']:.2f}% ± {unc['CH4_pct']['std']:.2f}%",
        f"{preds['Syngas_LHV']:.2f} ± {unc['Syngas_LHV']['std']:.2f} MJ/Nm³"
    )


def generate_compare_tab(feed_a_id, feed_b_id, reactor_type, temperature, er, steam_to_feed, progress=gr.Progress()):
    if progress is not None:
        progress(0.5, desc="Evaluating Feed A & Feed B Surrogate Models...")

    res_a = predict_syngas(feed_a_id, reactor_type, temperature, er, steam_to_feed)
    res_b = predict_syngas(feed_b_id, reactor_type, temperature, er, steam_to_feed)

    preds_a = res_a['predictions']
    preds_b = res_b['predictions']
    unc_a = res_a['uncertainty']
    unc_b = res_b['uncertainty']

    properties = ['H₂ (vol%)', 'CO (vol%)', 'CO₂ (vol%)', 'CH₄ (vol%)', 'LHV (MJ/Nm³)']
    vals_a = [preds_a['H2_pct'], preds_a['CO_pct'], preds_a['CO2_pct'], preds_a['CH4_pct'], preds_a['Syngas_LHV']]
    errs_a = [unc_a['H2_pct']['std'], unc_a['CO_pct']['std'], unc_a['CO2_pct']['std'], unc_a['CH4_pct']['std'], unc_a['Syngas_LHV']['std']]

    vals_b = [preds_b['H2_pct'], preds_b['CO_pct'], preds_b['CO2_pct'], preds_b['CH4_pct'], preds_b['Syngas_LHV']]
    errs_b = [unc_b['H2_pct']['std'], unc_b['CO_pct']['std'], unc_b['CO2_pct']['std'], unc_b['CH4_pct']['std'], unc_b['Syngas_LHV']['std']]

    deltas = [round(a - b, 2) for a, b in zip(vals_a, vals_b)]

    fig = go.Figure(data=[
        go.Bar(
            name=f'{feed_a_id}',
            x=properties,
            y=vals_a,
            error_y=dict(type='data', array=errs_a, visible=True),
            marker_color='#00897b',
            text=[f"{v:.2f}" for v in vals_a],
            textposition='auto'
        ),
        go.Bar(
            name=f'{feed_b_id}',
            x=properties,
            y=vals_b,
            error_y=dict(type='data', array=errs_b, visible=True),
            marker_color='#f57f17',
            text=[f"{v:.2f}" for v in vals_b],
            textposition='auto'
        )
    ])
    fig.update_layout(
        barmode='group',
        title=dict(
            text=f"<b>Comparative Syngas Benchmark: {feed_a_id} vs {feed_b_id}</b> ({reactor_type} at {temperature:.0f}°C)",
            font=dict(family="Inter, sans-serif", size=15, color="#0f172a")
        ),
        yaxis=dict(title="Value (vol% or MJ/Nm³)", gridcolor="#e2e8f0"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif", size=12, color="#475569"),
        margin=dict(t=50, b=30, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        height=440
    )
    fig = apply_dark_plot_style(fig)

    delta_html = f"""
    <div class="delta-grid">
        <div class="delta-card">
            <div class="delta-label">Δ H₂ ({feed_a_id} − {feed_b_id})</div>
            <div class="delta-val {'delta-pos' if deltas[0] >= 0 else 'delta-neg'}">{'+' if deltas[0] >= 0 else ''}{deltas[0]:.2f} vol%</div>
        </div>
        <div class="delta-card">
            <div class="delta-label">Δ CO ({feed_a_id} − {feed_b_id})</div>
            <div class="delta-val {'delta-pos' if deltas[1] >= 0 else 'delta-neg'}">{'+' if deltas[1] >= 0 else ''}{deltas[1]:.2f} vol%</div>
        </div>
        <div class="delta-card">
            <div class="delta-label">Δ CO₂ ({feed_a_id} − {feed_b_id})</div>
            <div class="delta-val {'delta-neg' if deltas[2] >= 0 else 'delta-pos'}">{'+' if deltas[2] >= 0 else ''}{deltas[2]:.2f} vol%</div>
        </div>
        <div class="delta-card">
            <div class="delta-label">Δ CH₄ ({feed_a_id} − {feed_b_id})</div>
            <div class="delta-val {'delta-pos' if deltas[3] >= 0 else 'delta-neg'}">{'+' if deltas[3] >= 0 else ''}{deltas[3]:.2f} vol%</div>
        </div>
        <div class="delta-card">
            <div class="delta-label">Δ Syngas LHV ({feed_a_id} − {feed_b_id})</div>
            <div class="delta-val {'delta-pos' if deltas[4] >= 0 else 'delta-neg'}">{'+' if deltas[4] >= 0 else ''}{deltas[4]:.2f} MJ/Nm³</div>
        </div>
    </div>
    """

    if progress is not None:
        progress(1.0, desc="Done")

    fig = apply_dark_plot_style(fig)

    return fig, delta_html


def generate_validation_tab():
    val_points = [
        "VAL-01<br>(P02 1000°C)", "VAL-02<br>(P02 1400°C)", "VAL-03<br>(P02 1800°C)",
        "VAL-04-07<br>(P03 350°C)",
        "VAL-08<br>(P04 900°C)", "VAL-09<br>(P04 950°C)", "VAL-10<br>(P04 1000°C)",
        "VAL-11<br>(P04 1050°C)", "VAL-12<br>(P04 1100°C)"
    ]
    exp_h2 = [21.0, 27.0, 32.0, 62.6, 16.53, 16.99, 17.29, 17.61, 18.34]
    model_h2 = [23.5, 29.2, 34.1, 3.73, 17.00, 17.19, 17.48, 17.48, 17.37]
    exp_co = [22.0, 25.0, 28.0, 3.2, 29.05, 31.62, 32.67, 33.97, 35.84]
    model_co = [24.1, 26.8, 29.9, 0.0, 18.81, 22.55, 36.02, 46.32, 56.88]

    fig = go.Figure(data=[
        go.Bar(name='Exp H₂ (vol%)', x=val_points, y=exp_h2, marker_color='#1565c0'),
        go.Bar(name='Model H₂ (vol%)', x=val_points, y=model_h2, marker_color='#64b5f6'),
        go.Bar(name='Exp CO (vol%)', x=val_points, y=exp_co, marker_color='#e65100'),
        go.Bar(name='Model CO (vol%)', x=val_points, y=model_co, marker_color='#ffb74d')
    ])
    fig.update_layout(
        barmode='group',
        title=dict(
            text="<b>Literature Experimental Validation (VAL-01 to VAL-12) vs. DWSIM/Surrogate Model</b>",
            font=dict(family="Inter, sans-serif", size=15, color="#0f172a")
        ),
        yaxis=dict(title="Concentration (vol% dry)", gridcolor="#e2e8f0"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Inter, sans-serif", size=11, color="#475569"),
        margin=dict(t=50, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="center", x=0.5),
        height=440
    )
    fig = apply_dark_plot_style(fig)
    return fig


def generate_tea_tab(feed_id, reactor_type, temperature, er, steam_to_feed, capacity, tipping_fee, progress=gr.Progress()):
    if progress is not None:
        progress(0.4, desc="Evaluating Dynamic Plant Sizing & Mass Balance...")
        progress(0.8, desc="Computing Tagged Economic Parameters in INR...")

    tea = compute_tea_inr(feed_id, reactor_type, temperature, er, steam_to_feed, capacity, tipping_fee)
    payback_str = f"{tea['payback']} Years" if isinstance(tea['payback'], (int, float)) else str(tea['payback'])

    cards_html = f"""
    <div class="tea-grid">
        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Total Capital Cost (CAPEX)</span>
                <span class="badge badge-lit">{tea['capex_tag']}</span>
            </div>
            <div class="tea-card-val text-primary">{format_inr(tea['capex_inr'])}</div>
            <div class="tea-card-sub">₹{tea['capex_inr']:,.0f} Total Initial Outlay</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Annual OPEX (Fixed + Power)</span>
                <span class="badge badge-ml">{tea['opex_tag']}</span>
            </div>
            <div class="tea-card-val text-danger">{format_inr(tea['opex_inr'])}/yr</div>
            <div class="tea-card-sub">₹{tea['opex_inr']:,.0f} / yr (8% CAPEX + Parasitic Load)</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Avoided Tipping Fee Savings</span>
                <span class="badge badge-lit">{tea['savings_tag']}</span>
            </div>
            <div class="tea-card-val text-success">{format_inr(tea['savings_inr'])}/yr</div>
            <div class="tea-card-sub">₹{tea['savings_inr']:,.0f} / yr Displaced Hazardous Tipping</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Syngas Power Revenue Credit</span>
                <span class="badge badge-ml">{tea['energy_tag']}</span>
            </div>
            <div class="tea-card-val text-info">{format_inr(tea['energy_inr'])}/yr</div>
            <div class="tea-card-sub">₹{tea['energy_inr']:,.0f} / yr (32% CHP Power @ ₹9.50/kWh)</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Net Annual Economic Benefit</span>
                <span class="badge badge-ml">{tea['net_tag']}</span>
            </div>
            <div class="tea-card-val text-accent">{format_inr(tea['net_benefit_inr'])}/yr</div>
            <div class="tea-card-sub">₹{tea['net_benefit_inr']:,.0f} / yr (Gross Revenues − OPEX)</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Simple Payback Period</span>
                <span class="badge badge-ml">{tea['payback_tag']}</span>
            </div>
            <div class="tea-card-val text-purple">{payback_str}</div>
            <div class="tea-card-sub">CAPEX / Net Annual Economic Benefit</div>
        </div>
    </div>
    """

    if progress is not None:
        progress(1.0, desc="Done")

    return cards_html


# ------------------------------------------------------------------------------
# TAB 5: OPTIMIZE OPERATING CONDITIONS
# ------------------------------------------------------------------------------
def generate_optimizer_tab(feed_id, reactor_type, objective, progress=gr.Progress()):
    if progress is not None:
        progress(0.3, desc="Scanning in-domain operational parameters...")
        progress(0.7, desc="Executing grid search over surrogate space...")

    # Grid search bounds strictly in-domain
    canonical_feed = FEED_MAP.get(feed_id, feed_id)
    if reactor_type == 'Plasma':
        temp_grid = np.linspace(700.0, 1200.0, 21)
        er_grid = np.linspace(0.15, 0.35, 9)
        cases = [{'T': t, 'ER': er, 'Steam': None} for t in temp_grid for er in er_grid]
    else:
        temp_grid = np.linspace(900.0, 1125.0, 10)
        steam_grid = [1.33]
        cases = [{'T': t, 'ER': None, 'Steam': s} for t in temp_grid for s in steam_grid]

    evaluated_points = []
    best_score = -1e9 if objective in ['max_h2', 'max_lhv'] else 1e9
    best_case = None

    for c in cases:
        res = predict_syngas(canonical_feed, reactor_type, c['T'], er=c['ER'], steam_to_feed=c['Steam'])
        if not res['in_domain']:
            continue
        preds = res['predictions']
        lhv = preds['Syngas_LHV']
        h2 = preds['H2_pct']

        # Cost per MJ
        capacity_tpd = 10.0
        annual_feed_kg = capacity_tpd * 1000.0 * 330.0
        capex_inr = capacity_tpd * (450000.0 if reactor_type == 'Plasma' else 320000.0) * USD_TO_INR_RATE
        base_opex = capex_inr * 0.08
        elec_cost = annual_feed_kg * (0.85 if reactor_type == 'Plasma' else 0.25) * 9.50
        total_opex = base_opex + elec_cost
        total_energy_mj = annual_feed_kg * 2.2 * lhv
        cost_mj = (total_opex / total_energy_mj) if total_energy_mj > 0 else 999.0

        if objective == 'max_h2':
            score = h2
            is_better = score > best_score
        elif objective == 'max_lhv':
            score = lhv
            is_better = score > best_score
        else:  # min_cost_per_mj
            score = cost_mj
            is_better = score < best_score

        point_data = {
            'Temperature_C': c['T'],
            'ER': c['ER'] if c['ER'] is not None else 'NR',
            'Steam_to_Feed': c['Steam'] if c['Steam'] is not None else 'NR',
            'H2_pct': h2,
            'CO_pct': preds['CO_pct'],
            'CO2_pct': preds['CO2_pct'],
            'CH4_pct': preds['CH4_pct'],
            'Syngas_LHV': lhv,
            'Cost_per_MJ_INR': round(cost_mj, 3),
            'Score': score,
            'Res': res
        }
        evaluated_points.append(point_data)

        if is_better:
            best_score = score
            best_case = point_data

    # Formatting Results
    preds_b = best_case['Res']['predictions']
    unc_b = best_case['Res']['uncertainty']

    best_html = f"""
    <div class="tea-grid">
        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Optimal Operating Point</span>
                <span class="badge badge-opt">OPTIMIZER RESULT</span>
            </div>
            <div class="tea-card-val text-primary">{best_case['Temperature_C']:.0f}°C</div>
            <div class="tea-card-sub">
                {'ER: ' + str(best_case['ER']) if reactor_type == 'Plasma' else 'Steam/Feed: 1.33'}
            </div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Predicted H₂ Yield</span>
                <span class="badge badge-ml">ML PREDICTION</span>
            </div>
            <div class="tea-card-val text-info">{preds_b['H2_pct']:.2f}%</div>
            <div class="tea-card-sub">Ensemble Spread: ±{unc_b['H2_pct']['std']:.2f}% (P10: {unc_b['H2_pct']['p10']:.1f}%, P90: {unc_b['H2_pct']['p90']:.1f}%)</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Predicted Syngas LHV</span>
                <span class="badge badge-ml">ML PREDICTION</span>
            </div>
            <div class="tea-card-val text-accent">{preds_b['Syngas_LHV']:.2f} MJ/Nm³</div>
            <div class="tea-card-sub">Ensemble Spread: ±{unc_b['Syngas_LHV']['std']:.2f} MJ/Nm³</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Syngas Production Cost</span>
                <span class="badge badge-opt">OPTIMIZER RESULT</span>
            </div>
            <div class="tea-card-val text-success">₹{best_case['Cost_per_MJ_INR']:.2f} / MJ</div>
            <div class="tea-card-sub">Levelized Operating OPEX per Syngas Thermal MJ</div>
        </div>
    </div>

    <div class="alert-banner alert-warning" style="margin-top: 18px;">
        <div class="alert-header">
            <span class="alert-icon">📌</span>
            <span class="alert-title">Grid Search Methodology & Caveats</span>
        </div>
        <div class="alert-body">
            Evaluated {len(evaluated_points)} in-domain operational points across the verified DWSIM training envelope.
            This represents an in-domain mathematical optimum of the surrogate model, not a physical guarantee of real-world optimality.
        </div>
    </div>
    """

    df_grid = pd.DataFrame(evaluated_points).sort_values(by='Score', ascending=(objective == 'min_cost_per_mj')).head(5)
    df_display = df_grid[['Temperature_C', 'ER', 'Steam_to_Feed', 'H2_pct', 'CO_pct', 'CO2_pct', 'CH4_pct', 'Syngas_LHV', 'Cost_per_MJ_INR']]

    if progress is not None:
        progress(1.0, desc="Done")

    return best_html, df_display


# ------------------------------------------------------------------------------
# TAB 6: SCALE TO DEPLOYMENT (MODULAR SIZING)
# ------------------------------------------------------------------------------
def generate_scaling_tab(daily_waste_kg, unit_capacity_kg, feed_id, reactor_type, temperature, er, steam_to_feed, tipping_fee, progress=gr.Progress()):
    if progress is not None:
        progress(0.4, desc="Computing Modular Sizing & Parallel Units...")
        progress(0.8, desc="Scaling CAPEX/OPEX Financial Projections...")

    daily_waste_kg = max(1.0, float(daily_waste_kg))
    unit_capacity_kg = max(1.0, float(unit_capacity_kg))

    num_units = math.ceil(daily_waste_kg / unit_capacity_kg)
    installed_capacity_kg_day = num_units * unit_capacity_kg
    installed_capacity_tpd = installed_capacity_kg_day / 1000.0
    actual_tpd = daily_waste_kg / 1000.0
    utilization_pct = (daily_waste_kg / installed_capacity_kg_day) * 100.0

    annual_days = 330.0
    annual_actual_tonnes = actual_tpd * annual_days
    annual_actual_kg = annual_actual_tonnes * 1000.0

    dt_res = predict_syngas(feed_id, reactor_type, temperature, er, steam_to_feed)
    preds = dt_res['predictions']
    lhv = preds['Syngas_LHV']

    # Scaled CAPEX
    if reactor_type == 'Plasma':
        unit_capex_usd = 450000.0
        capex_tag = 'literature-based'
        parasitic_kwh_kg = 0.85
    else:
        unit_capex_usd = 320000.0
        capex_tag = 'literature-based'
        parasitic_kwh_kg = 0.25

    total_capex_inr = installed_capacity_tpd * unit_capex_usd * USD_TO_INR_RATE
    single_module_capex_inr = total_capex_inr / num_units

    # Scaled OPEX
    base_opex_inr = total_capex_inr * 0.08
    elec_rate_inr = 9.50
    annual_parasitic_cost_inr = (annual_actual_kg * parasitic_kwh_kg) * elec_rate_inr
    total_annual_opex_inr = base_opex_inr + annual_parasitic_cost_inr

    # Scaled Revenues
    avoided_tipping_revenue_inr = annual_actual_tonnes * tipping_fee
    annual_syngas_nm3 = annual_actual_kg * 2.2
    annual_thermal_mj = annual_syngas_nm3 * lhv
    annual_elec_kwh = (annual_thermal_mj / 3.6) * 0.32
    annual_energy_revenue_inr = annual_elec_kwh * elec_rate_inr

    gross_revenue_inr = avoided_tipping_revenue_inr + annual_energy_revenue_inr
    net_annual_benefit_inr = gross_revenue_inr - total_annual_opex_inr

    if net_annual_benefit_inr > 0:
        payback_years = round(total_capex_inr / net_annual_benefit_inr, 2)
        payback_str = f"{payback_years} Years"
    else:
        payback_str = "No Payback (< 0)"

    cards_html = f"""
    <div class="tea-grid">
        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Modular Reactor Sizing</span>
                <span class="badge badge-scale">SCALING ASSUMPTION</span>
            </div>
            <div class="tea-card-val text-primary">{num_units} Units</div>
            <div class="tea-card-sub">{installed_capacity_kg_day:,.0f} kg/day Installed ({utilization_pct:.1f}% Utilization)</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Single Module CAPEX</span>
                <span class="badge badge-lit">{capex_tag}</span>
            </div>
            <div class="tea-card-val text-info">{format_inr(single_module_capex_inr)}</div>
            <div class="tea-card-sub">Per {unit_capacity_kg:.0f} kg/day Modular Reactor Unit</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Total Installed CAPEX</span>
                <span class="badge badge-lit">{capex_tag}</span>
            </div>
            <div class="tea-card-val text-accent">{format_inr(total_capex_inr)}</div>
            <div class="tea-card-sub">{num_units} × Single Module Outlay</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Scaled Annual OPEX</span>
                <span class="badge badge-ml">estimated</span>
            </div>
            <div class="tea-card-val text-danger">{format_inr(total_annual_opex_inr)}/yr</div>
            <div class="tea-card-sub">Fixed Maintenance (8%) + Parasitic Power</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Net Annual Economic Benefit</span>
                <span class="badge badge-ml">estimated</span>
            </div>
            <div class="tea-card-val text-success">{format_inr(net_annual_benefit_inr)}/yr</div>
            <div class="tea-card-sub">Tipping Savings + Power Credits − OPEX</div>
        </div>

        <div class="tea-card">
            <div class="tea-card-header">
                <span class="tea-card-label">Scaled Simple Payback</span>
                <span class="badge badge-ml">estimated</span>
            </div>
            <div class="tea-card-val text-purple">{payback_str}</div>
            <div class="tea-card-sub">Total CAPEX / Scaled Net Annual Benefit</div>
        </div>
    </div>
    """

    if progress is not None:
        progress(1.0, desc="Done")

    return cards_html


def apply_preset(preset_choice):
    presets = {
        "Small Clinic / Primary Health Centre (20 kg/day)": 20.0,
        "District Hospital (150 kg/day)": 150.0,
        "Regional Hospital Cluster (500 kg/day)": 500.0,
        "Large Medical College & Hospital (1,500 kg/day)": 1500.0
    }
    return presets.get(preset_choice, 150.0)


# ------------------------------------------------------------------------------
# TAB 7: EXPORT FILES
# ------------------------------------------------------------------------------
def generate_export_files(feed_id, reactor_type, temperature, er, steam_to_feed, capacity, tipping_fee, progress=gr.Progress()):
    if progress is not None:
        progress(0.5, desc="Packaging Simulation CSV and Formatted HTML Report...")

    tea = compute_tea_inr(feed_id, reactor_type, temperature, er, steam_to_feed, capacity, tipping_fee)
    preds = tea['dt_res']['predictions']
    unc = tea['dt_res']['uncertainty']

    csv_data = {
        'Parameter': [
            'Timestamp', 'Feed_ID', 'Reactor_Type', 'Temperature_C', 'ER', 'Steam_to_Feed',
            'In_Domain', 'Predicted_H2_pct', 'H2_Ensemble_Std', 'Predicted_CO_pct', 'CO_Ensemble_Std',
            'Predicted_CO2_pct', 'CO2_Ensemble_Std', 'Predicted_CH4_pct', 'CH4_Ensemble_Std',
            'Predicted_Syngas_LHV_MJ_Nm3', 'LHV_Ensemble_Std', 'Plant_Capacity_TPD', 'Exchange_Rate_USD_to_INR',
            'Total_CAPEX_INR', 'Total_Annual_OPEX_INR', 'Annual_Disposal_Savings_INR',
            'Annual_Syngas_Revenue_INR', 'Net_Annual_Benefit_INR', 'Simple_Payback_Years'
        ],
        'Value': [
            pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'), feed_id, reactor_type, temperature,
            er if reactor_type == 'Plasma' else 'NR', steam_to_feed if reactor_type == 'Fluidized_Bed' else 'NR',
            tea['dt_res']['in_domain'], preds['H2_pct'], unc['H2_pct']['std'], preds['CO_pct'], unc['CO_pct']['std'],
            preds['CO2_pct'], unc['CO2_pct']['std'], preds['CH4_pct'], unc['CH4_pct']['std'],
            preds['Syngas_LHV'], unc['Syngas_LHV']['std'], capacity, USD_TO_INR_RATE,
            tea['capex_inr'], tea['opex_inr'], tea['savings_inr'], tea['energy_inr'],
            tea['net_benefit_inr'], tea['payback']
        ],
        'Provenance_Tag': [
            'N/A', 'Literature (P01-P03)', 'Simulation Grid', 'Operational Input', 'Operational Input', 'Operational Input',
            'Digital Twin Check', 'ML Surrogate v2', 'Ensemble Spread', 'ML Surrogate v2', 'Ensemble Spread',
            'ML Surrogate v2', 'Ensemble Spread', 'ML Surrogate v2', 'Ensemble Spread',
            'ML Surrogate v2', 'Ensemble Spread', 'Scenario', 'Assumed (₹96.5/$)',
            tea['capex_tag'], tea['opex_tag'], tea['savings_tag'], tea['energy_tag'],
            tea['net_tag'], tea['payback_tag']
        ]
    }
    df_export = pd.DataFrame(csv_data)
    export_dir = Path(tempfile.mkdtemp(prefix="gasification_export_"))
    csv_path = export_dir / 'session_export.csv'
    df_export.to_csv(csv_path, index=False, encoding='utf-8-sig')

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Gasification Simulation & TEA Report</title>
        <style>
            body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 30px; color: #1e293b; background: #f8fafc; }}
            .container {{ max-width: 900px; margin: auto; background: #ffffff; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }}
            h1 {{ color: #00695c; margin-bottom: 4px; font-size: 1.7rem; }}
            h2 {{ color: #0f172a; margin-top: 24px; font-size: 1.2rem; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 0.92rem; }}
            th, td {{ border: 1px solid #e2e8f0; padding: 10px 14px; text-align: left; }}
            th {{ background-color: #f1f5f9; color: #334155; font-weight: 600; }}
            tr:nth-child(even) {{ background-color: #f8fafc; }}
            .tag {{ padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; background: #e2e8f0; color: #334155; }}
            .footer {{ margin-top: 30px; font-size: 0.8rem; color: #94a3b8; text-align: center; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>⚡ Decentralized Medical Waste Gasification: Simulation & TEA Report (v2)</h1>
            <p style="color: #64748b; font-size: 0.9rem;">Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Operational Configuration:</strong> {feed_id} | {reactor_type} at {temperature:.1f}°C | Scale: {capacity} Tonnes/Day</p>
            
            <h2>1. Predicted Syngas Performance (Dry Basis with Uncertainty Spread)</h2>
            <table>
                <tr><th>Species / Property</th><th>Predicted Value (Mean ± 1σ)</th><th>Data Type & Provenance</th></tr>
                <tr><td>Hydrogen (H₂)</td><td>{preds['H2_pct']:.2f}% ± {unc['H2_pct']['std']:.2f}%</td><td><span class="tag">ML Surrogate v2</span></td></tr>
                <tr><td>Carbon Monoxide (CO)</td><td>{preds['CO_pct']:.2f}% ± {unc['CO_pct']['std']:.2f}%</td><td><span class="tag">ML Surrogate v2</span></td></tr>
                <tr><td>Carbon Dioxide (CO₂)</td><td>{preds['CO2_pct']:.2f}% ± {unc['CO2_pct']['std']:.2f}%</td><td><span class="tag">ML Surrogate v2</span></td></tr>
                <tr><td>Methane (CH₄)</td><td>{preds['CH4_pct']:.2f}% ± {unc['CH4_pct']['std']:.2f}%</td><td><span class="tag">ML Surrogate v2</span></td></tr>
                <tr><td>Syngas Lower Heating Value (LHV)</td><td>{preds['Syngas_LHV']:.2f} ± {unc['Syngas_LHV']['std']:.2f} MJ/Nm³</td><td><span class="tag">ML Surrogate v2</span></td></tr>
            </table>

            <h2>2. Techno-Economic Indicators (Standardized in ₹ INR)</h2>
            <table>
                <tr><th>Financial Indicator</th><th>Value in INR</th><th>Provenance Tag</th></tr>
                <tr><td>Total Plant CAPEX</td><td>{format_inr(tea['capex_inr'])} (₹{tea['capex_inr']:,.0f})</td><td><span class="tag">{tea['capex_tag']}</span></td></tr>
                <tr><td>Total Annual OPEX</td><td>{format_inr(tea['opex_inr'])}/yr (₹{tea['opex_inr']:,.0f})</td><td><span class="tag">{tea['opex_tag']}</span></td></tr>
                <tr><td>Avoided Disposal Savings</td><td>{format_inr(tea['savings_inr'])}/yr (₹{tea['savings_inr']:,.0f})</td><td><span class="tag">{tea['savings_tag']}</span></td></tr>
                <tr><td>Syngas Energy Revenue Credit</td><td>{format_inr(tea['energy_inr'])}/yr (₹{tea['energy_inr']:,.0f})</td><td><span class="tag">{tea['energy_tag']}</span></td></tr>
                <tr><td>Net Annual Economic Benefit</td><td>{format_inr(tea['net_benefit_inr'])}/yr (₹{tea['net_benefit_inr']:,.0f})</td><td><span class="tag">{tea['net_tag']}</span></td></tr>
                <tr><td>Simple Payback Period</td><td>{tea['payback']} Years</td><td><span class="tag">{tea['payback_tag']}</span></td></tr>
            </table>

            <div class="footer">
                1D Hydrodynamic-Kinetic Modeling and TEA of Decentralized Medical Waste Gasification<br>
                Academic simulation tool. Estimates are consistent with DWSIM surrogate boundaries and not certified engineering designs.
            </div>
        </div>
    </body>
    </html>
    """
    html_path = export_dir / 'session_report.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    if progress is not None:
        progress(1.0, desc="Done")

    return str(csv_path), str(html_path)


# ------------------------------------------------------------------------------
# GRADIO APPLICATION LAYOUT & POLISHED CSS (gr.Blocks)
# ------------------------------------------------------------------------------
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

.gradio-container {
    max-width: 1300px !important;
    margin: 0 auto !important;
}

/* Header Container (Dark Green Background with Explicit White Text) */
.app-header {
    background: linear-gradient(135deg, #004d40 0%, #00695c 60%, #00897b 100%) !important;
    color: #ffffff !important;
    padding: 24px 30px;
    border-radius: 12px;
    margin-bottom: 22px;
    box-shadow: 0 4px 16px rgba(0, 77, 64, 0.15);
}

.app-header * {
    color: #ffffff !important;
}

.app-title {
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0 0 6px 0;
    color: #ffffff !important;
    letter-spacing: -0.02em;
}

.app-subtitle {
    color: #b2dfdb !important;
    font-size: 0.95rem;
    margin: 0 0 16px 0;
}

/* Badges */
.badge-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.badge {
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #ffffff !important;
}

.badge-lit { background: #1976d2 !important; color: #ffffff !important; }
.badge-dwsim { background: #2e7d32 !important; color: #ffffff !important; }
.badge-ml { background: #e65100 !important; color: #ffffff !important; }
.badge-econ { background: #7b1fa2 !important; color: #ffffff !important; }
.badge-opt { background: #00838f !important; color: #ffffff !important; }
.badge-scale { background: #4527a0 !important; color: #ffffff !important; }

/* Micro-Copy */
.micro-copy {
    font-size: 0.8rem;
    color: #475569 !important;
    margin-top: 4px;
    margin-bottom: 12px;
}

/* Alert Banners & Callout Boxes (Light Background with Forced Dark Text) */
.alert-banner {
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 16px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.03);
}

.alert-banner, .alert-banner * {
    color: #1f2937 !important;
}

.alert-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
}

.alert-title {
    font-weight: 700 !important;
    font-size: 0.95rem;
    color: #111827 !important;
}

.alert-body {
    font-size: 0.88rem;
    line-height: 1.5;
    color: #1f2937 !important;
}

.alert-body b, .alert-body strong {
    color: #111827 !important;
    font-weight: 700 !important;
}

.alert-success {
    background-color: #f0fdf4 !important;
    border-left: 5px solid #16a34a !important;
}

.alert-success, .alert-success * {
    color: #14532d !important;
}

.alert-success .alert-title {
    color: #14532d !important;
}

.alert-success .alert-body {
    color: #166534 !important;
}

.alert-warning {
    background-color: #fffbeb !important;
    border-left: 5px solid #d97706 !important;
}

.alert-warning, .alert-warning * {
    color: #78350f !important;
}

.alert-warning .alert-title {
    color: #78350f !important;
}

.alert-warning .alert-body {
    color: #854d0e !important;
}

.alert-error {
    background-color: #fef2f2 !important;
    border-left: 5px solid #dc2626 !important;
}

.alert-error, .alert-error * {
    color: #7f1d1d !important;
}

.alert-error .alert-title {
    color: #7f1d1d !important;
}

.alert-error .alert-body {
    color: #991b1b !important;
}

/* TEA Grid & Output Cards (White Background with Explicit Dark Text) */
.tea-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 16px;
    margin-top: 14px;
}

.tea-card {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px;
    padding: 18px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    color: #1f2937 !important;
}

.tea-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
}

.tea-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.tea-card-label {
    font-size: 0.85rem;
    font-weight: 600 !important;
    color: #374151 !important;
}

.tea-card-val {
    font-size: 1.65rem;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    margin: 6px 0;
}

.tea-card-sub {
    font-size: 0.78rem;
    color: #4b5563 !important;
}

/* Color classes for Values on Light Cards */
.text-primary { color: #004d40 !important; }
.text-danger { color: #b91c1c !important; }
.text-success { color: #15803d !important; }
.text-info { color: #0369a1 !important; }
.text-accent { color: #b45309 !important; }
.text-purple { color: #6d28d9 !important; }

/* Delta Benchmark Cards */
.delta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-top: 16px;
}

.delta-card {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px;
    padding: 12px 14px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    color: #1f2937 !important;
}

.delta-label {
    font-size: 0.78rem;
    font-weight: 600 !important;
    color: #4b5563 !important;
    margin-bottom: 4px;
}

.delta-val {
    font-size: 1.15rem;
    font-weight: 700 !important;
}

.delta-pos { color: #15803d !important; }
.delta-neg { color: #b91c1c !important; }

/* Buttons */
button.primary {
    background: linear-gradient(135deg, #00695c 0%, #004d40 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 6px rgba(0, 77, 64, 0.2) !important;
}

button.primary:hover {
    box-shadow: 0 4px 12px rgba(0, 77, 64, 0.35) !important;
    transform: translateY(-1px) !important;
}

/* Footer (Light Background with Explicit Dark Text) */
.app-footer {
    margin-top: 36px;
    padding: 22px 24px;
    background: #f8fafc !important;
    border-top: 1px solid #e2e8f0 !important;
    border-radius: 10px;
    text-align: center;
    color: #475569 !important;
    font-size: 0.85rem;
    line-height: 1.6;
}

.app-footer, .app-footer * {
    color: #475569 !important;
}

.app-footer strong {
    color: #0f172a !important;
    font-weight: 700 !important;
}
"""

custom_theme = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="amber",
    neutral_hue="slate"
)

with gr.Blocks(title="Medical Waste Gasification Digital Twin & TEA (v2)") as demo:

    # Persistent Application Header
    gr.HTML("""
    <div class="app-header">
        <div class="app-title">⚡ Decentralized Medical Waste Gasification: Digital Twin & TEA</div>
        <div class="app-subtitle">
            1D Hydrodynamic-Kinetic Modeling, Machine Learning Surrogate (v2) & Techno-Economic Analysis Dashboard
        </div>
        <div class="badge-row">
            <span class="badge badge-lit">📘 LITERATURE DATA</span>
            <span class="badge badge-dwsim">📗 DWSIM SIMULATION</span>
            <span class="badge badge-ml">📙 ML PREDICTION (v2)</span>
            <span class="badge badge-econ">🟣 ECONOMIC ASSUMPTION</span>
            <span class="badge badge-opt">🎯 OPTIMIZER RESULT</span>
            <span class="badge badge-scale">🏥 SCALING ASSUMPTION</span>
        </div>
    </div>
    """)

    # Main Navigation Tabs
    with gr.Tabs():

        # ======================================================================
        # TAB 1: PREDICT (UNCERTAINTY-ENABLED)
        # ======================================================================
        with gr.TabItem("🔥 Predict"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🧪 Operational Inputs")
                    t1_feed = gr.Dropdown(
                        choices=FEED_CHOICES,
                        value="Feed_MW-S1",
                        label="Representative Feedstock (5 Verified Literature Feeds)",
                        info="Selects ultimate composition from P01, P02, or P03"
                    )
                    gr.Markdown('<div class="micro-copy">Feed ultimate analysis with inert Ash & Si handling.</div>')

                    t1_reactor = gr.Radio(
                        choices=["Plasma", "Fluidized_Bed"],
                        value="Plasma",
                        label="⚗️ Gasifier Technology",
                        info="Thermal Plasma (Air/Plasma) vs. Fluidized Bed (Steam + Converter Gas)"
                    )
                    gr.Markdown('<div class="micro-copy">Configures thermodynamic baseline and calibration scaling factors.</div>')

                    t1_temp = gr.Slider(
                        minimum=400.0, maximum=1300.0, value=1000.0, step=25.0,
                        label="🌡️ Reactor Operating Temperature (°C) [Plasma Valid: 700–1200]"
                    )
                    gr.Markdown('<div class="micro-copy">Primary thermodynamic driving force for cracking & reforming.</div>')

                    t1_er = gr.Slider(
                        minimum=0.10, maximum=0.45, value=0.25, step=0.01,
                        label="💨 Equivalence Ratio (ER) [Valid: 0.15–0.35]",
                        visible=True
                    )
                    gr.Markdown('<div class="micro-copy">Actual O₂ / Stoichiometric O₂ supplied via air plasma torch.</div>')

                    t1_steam = gr.Slider(
                        minimum=0.50, maximum=2.50, value=1.33, step=0.01,
                        label="💧 Steam-to-Feed Ratio (m³/kg) [Valid: 1.33 strictly]",
                        visible=False
                    )
                    gr.Markdown('<div class="micro-copy">Steam oxidant mass throughput ratio for fluidized bed reforming.</div>')

                with gr.Column(scale=2):
                    gr.Markdown("### 📈 Predicted Syngas Performance (Mean ± 1σ Ensemble Spread)")
                    t1_banner = gr.HTML()
                    t1_chart = gr.Plot()
                    with gr.Row():
                        t1_h2 = gr.Textbox(label="H₂ (Hydrogen)", interactive=False)
                        t1_co = gr.Textbox(label="CO (Carbon Monoxide)", interactive=False)
                        t1_co2 = gr.Textbox(label="CO₂ (Carbon Dioxide)", interactive=False)
                        t1_ch4 = gr.Textbox(label="CH₄ (Methane)", interactive=False)
                        t1_lhv = gr.Textbox(label="Syngas LHV", interactive=False)

            t1_reactor.change(
                fn=update_reactor_controls,
                inputs=[t1_reactor],
                outputs=[t1_temp, t1_er, t1_steam]
            )

            predict_inputs = [t1_feed, t1_reactor, t1_temp, t1_er, t1_steam]
            predict_outputs = [t1_banner, t1_chart, t1_h2, t1_co, t1_co2, t1_ch4, t1_lhv]

            for inp in predict_inputs:
                inp.change(fn=generate_predict_tab, inputs=predict_inputs, outputs=predict_outputs)

            demo.load(fn=generate_predict_tab, inputs=predict_inputs, outputs=predict_outputs)

        # ======================================================================
        # TAB 2: COMPARE FEEDS
        # ======================================================================
        with gr.TabItem("📊 Compare Feeds"):
            gr.Markdown("### ⚖️ Multi-Feed Benchmark & Delta Analysis")
            gr.Markdown("Compare any two independent verified medical waste feeds under identical gasification conditions.")
            with gr.Row():
                t2_feed_a = gr.Dropdown(choices=FEED_CHOICES, value="Feed_MW-S1", label="🧪 Feedstock A")
                t2_feed_b = gr.Dropdown(choices=FEED_CHOICES, value="Feed_MW-S3", label="🧪 Feedstock B")
            with gr.Row():
                t2_reactor = gr.Radio(choices=["Plasma", "Fluidized_Bed"], value="Plasma", label="⚗️ Gasifier Technology")
                t2_temp = gr.Slider(minimum=700.0, maximum=1200.0, value=1000.0, step=25.0, label="🌡️ Temperature (°C)")
                t2_er = gr.Slider(minimum=0.15, maximum=0.35, value=0.25, step=0.01, label="💨 ER (Plasma)", visible=True)
                t2_steam = gr.Slider(minimum=0.5, maximum=2.5, value=1.33, step=0.01, label="💧 Steam/Feed (FB)", visible=False)

            t2_chart = gr.Plot()
            t2_deltas = gr.HTML()

            t2_reactor.change(
                fn=lambda r: (gr.update(visible=(r == 'Plasma')), gr.update(visible=(r == 'Fluidized_Bed'))),
                inputs=[t2_reactor],
                outputs=[t2_er, t2_steam]
            )

            t2_inputs = [t2_feed_a, t2_feed_b, t2_reactor, t2_temp, t2_er, t2_steam]
            for inp in t2_inputs:
                inp.change(fn=generate_compare_tab, inputs=t2_inputs, outputs=[t2_chart, t2_deltas])

            demo.load(fn=generate_compare_tab, inputs=t2_inputs, outputs=[t2_chart, t2_deltas])

        # ======================================================================
        # TAB 3: VALIDATION
        # ======================================================================
        with gr.TabItem("✅ Validation"):
            gr.Markdown("""
            ### 🔍 Literature Experimental Validation Benchmark (VAL-01 to VAL-12)
            > **Scientific Integrity Notice:** Real experimental data vs. DWSIM thermodynamic surrogate predictions. Real gaps and regime limits are shown honestly.
            """)
            t3_chart = gr.Plot()
            demo.load(fn=generate_validation_tab, inputs=[], outputs=[t3_chart])

            gr.HTML("""
            <div class="alert-banner alert-warning" style="margin-top: 18px;">
                <div class="alert-header">
                    <span class="alert-icon">📌</span>
                    <span class="alert-title">Documented Epistemic Takeaways</span>
                </div>
                <div class="alert-body">
                    • <b>High-Temperature Plasma (VAL-01 to VAL-03, 1000–1800°C):</b> Good agreement with experimental literature (±3–10% absolute deviation).<br>
                    • <b>Low-Temperature Plasma (VAL-04 to VAL-07, ~350°C):</b> Total physical mismatch (thermal equilibrium predicts &lt;0.5% H₂ vs. 62.6% H₂ experimental due to non-thermal electron-impact dissociation).<br>
                    • <b>Fluidized Bed (VAL-08 to VAL-12, 900–1100°C):</b> Calibrated using empirical scaling factors (H₂ ×0.398, CO ×2.296) fitted to Qin et al. 2023.
                </div>
            </div>
            """)

        # ======================================================================
        # TAB 4: TEA (INR ₹)
        # ======================================================================
        with gr.TabItem("💰 TEA (INR ₹)"):
            gr.Markdown("### 💼 Decentralized Facility Techno-Economic Analysis (Standardized in ₹ INR)")
            gr.Markdown("All capital costs, operating expenses, and revenues are standardized in Indian Rupees (₹) with explicit provenance tags.")
            with gr.Row():
                t4_feed = gr.Dropdown(choices=FEED_CHOICES, value="Feed_MW-S1", label="🧪 Feedstock")
                t4_reactor = gr.Radio(choices=["Plasma", "Fluidized_Bed"], value="Plasma", label="⚗️ Reactor Technology")
                t4_temp = gr.Slider(minimum=700.0, maximum=1200.0, value=1000.0, step=25.0, label="🌡️ Temperature (°C)")
                t4_er = gr.Slider(minimum=0.15, maximum=0.35, value=0.25, step=0.01, label="💨 ER (Plasma)", visible=True)
                t4_steam = gr.Slider(minimum=0.5, maximum=2.5, value=1.33, step=0.01, label="💧 Steam/Feed", visible=False)

            with gr.Row():
                t4_cap = gr.Slider(minimum=1.0, maximum=50.0, value=10.0, step=1.0, label="🏭 Facility Processing Capacity (Tonnes/Day)")
                t4_tip = gr.Number(value=33775.0, label="🏷️ Avoided Medical Waste Tipping Fee (₹/Tonne)", info="Baseline converted from $350/tonne @ documented ₹96.5/$1 rate")

            t4_reactor.change(
                fn=lambda r: (gr.update(visible=(r == 'Plasma')), gr.update(visible=(r == 'Fluidized_Bed'))),
                inputs=[t4_reactor],
                outputs=[t4_er, t4_steam]
            )

            t4_cards = gr.HTML()

            t4_inputs = [t4_feed, t4_reactor, t4_temp, t4_er, t4_steam, t4_cap, t4_tip]
            for inp in t4_inputs:
                inp.change(fn=generate_tea_tab, inputs=t4_inputs, outputs=[t4_cards])

            demo.load(fn=generate_tea_tab, inputs=t4_inputs, outputs=[t4_cards])

        # ======================================================================
        # TAB 5: OPTIMIZE
        # ======================================================================
        with gr.TabItem("🎯 Optimize"):
            gr.Markdown("### 🎯 Operating Conditions Optimizer (In-Domain Grid Search)")
            gr.Markdown("Find optimal gasification temperature and stoichiometry strictly within the verified surrogate training domain.")
            with gr.Row():
                t5_opt_feed = gr.Dropdown(choices=FEED_CHOICES, value="Feed_MW-S1", label="🧪 Feedstock")
                t5_opt_reactor = gr.Radio(choices=["Plasma", "Fluidized_Bed"], value="Plasma", label="⚗️ Reactor Technology")
                t5_opt_obj = gr.Dropdown(
                    choices=[
                        ("Maximize Hydrogen Yield (H₂ vol%)", "max_h2"),
                        ("Maximize Syngas Energy (LHV MJ/Nm³)", "max_lhv"),
                        ("Minimize Syngas Cost (₹/MJ)", "min_cost_per_mj")
                    ],
                    value="max_h2",
                    label="🎯 Optimization Objective"
                )
            t5_opt_btn = gr.Button("🔍 Find Best In-Domain Operating Conditions", variant="primary", elem_classes="primary")
            
            t5_opt_cards = gr.HTML()
            gr.Markdown("#### 📋 Top 5 Candidate Operating Points Evaluated")
            t5_opt_table = gr.Dataframe(interactive=False)

            t5_opt_btn.click(
                fn=generate_optimizer_tab,
                inputs=[t5_opt_feed, t5_opt_reactor, t5_opt_obj],
                outputs=[t5_opt_cards, t5_opt_table]
            )

            demo.load(
                fn=generate_optimizer_tab,
                inputs=[t5_opt_feed, t5_opt_reactor, t5_opt_obj],
                outputs=[t5_opt_cards, t5_opt_table]
            )

        # ======================================================================
        # TAB 6: SCALE TO DEPLOYMENT
        # ======================================================================
        with gr.TabItem("🏥 Scale to Deployment"):
            gr.Markdown("### 🏥 Decentralized On-Site Sizing & Modular Deployment Calculator")
            gr.Markdown("Size multi-unit modular gasifiers for hospitals, clinics, and healthcare clusters with scaled TEA financials.")
            with gr.Row():
                t6_preset = gr.Dropdown(
                    choices=[
                        "Small Clinic / Primary Health Centre (20 kg/day)",
                        "District Hospital (150 kg/day)",
                        "Regional Hospital Cluster (500 kg/day)",
                        "Large Medical College & Hospital (1,500 kg/day)"
                    ],
                    value="District Hospital (150 kg/day)",
                    label="📋 Facility Scale Presets (Illustrative Examples)",
                    info="Quickly populates typical daily generation rates"
                )
                t6_waste_kg = gr.Number(value=150.0, label="🏥 Daily Waste Generation (kg/day)", info="User-specified facility medical waste generation")
                t6_unit_cap = gr.Number(value=50.0, label="⚙️ Per-Unit Reactor Capacity (kg/day)", info="ASSUMED default modular pilot unit (user-editable)")

            with gr.Row():
                t6_feed = gr.Dropdown(choices=FEED_CHOICES, value="Feed_MW-S1", label="🧪 Feedstock")
                t6_reactor = gr.Radio(choices=["Plasma", "Fluidized_Bed"], value="Plasma", label="⚗️ Reactor Technology")
                t6_temp = gr.Slider(minimum=700.0, maximum=1200.0, value=1000.0, step=25.0, label="🌡️ Temperature (°C)")
                t6_er = gr.Slider(minimum=0.15, maximum=0.35, value=0.25, step=0.01, label="💨 ER (Plasma)", visible=True)
                t6_steam = gr.Slider(minimum=0.5, maximum=2.5, value=1.33, step=0.01, label="💧 Steam/Feed", visible=False)
                t6_tip = gr.Number(value=33775.0, label="🏷️ Avoided Tipping Fee (₹/Tonne)")

            t6_preset.change(fn=apply_preset, inputs=[t6_preset], outputs=[t6_waste_kg])

            t6_reactor.change(
                fn=lambda r: (gr.update(visible=(r == 'Plasma')), gr.update(visible=(r == 'Fluidized_Bed'))),
                inputs=[t6_reactor],
                outputs=[t6_er, t6_steam]
            )

            t6_cards = gr.HTML()

            t6_inputs = [t6_waste_kg, t6_unit_cap, t6_feed, t6_reactor, t6_temp, t6_er, t6_steam, t6_tip]
            for inp in t6_inputs:
                inp.change(fn=generate_scaling_tab, inputs=t6_inputs, outputs=[t6_cards])

            demo.load(fn=generate_scaling_tab, inputs=t6_inputs, outputs=[t6_cards])

        # ======================================================================
        # TAB 7: EXPORT
        # ======================================================================
        with gr.TabItem("📥 Export"):
            gr.Markdown("### 📦 Export Current Session Data & Comprehensive Report")
            gr.Markdown("Package all simulation parameters, predicted yields with uncertainty spread, and itemized TEA figures into downloadable CSV and formatted HTML report files.")
            t7_btn = gr.Button("📦 Package & Generate Download Files", variant="primary", elem_classes="primary")
            with gr.Row():
                t7_csv_file = gr.File(label="📄 Download Simulation Data (CSV)")
                t7_html_file = gr.File(label="📑 Download Comprehensive Summary Report (HTML)")

            t7_btn.click(
                fn=generate_export_files,
                inputs=[t1_feed, t1_reactor, t1_temp, t1_er, t1_steam, t4_cap, t4_tip],
                outputs=[t7_csv_file, t7_html_file]
            )

    # Polished Academic Footer
    gr.HTML("""
    <div class="app-footer">
        <strong>1D Hydrodynamic-Kinetic Modeling and TEA of Decentralized Medical Waste Gasification</strong><br>
        <span style="font-size: 0.8rem; color: #475569;">
            Academic Simulation Tool: Predictions are consistent with DWSIM surrogate boundaries and do not constitute certified engineering design.
        </span>
    </div>
    """)

if __name__ == '__main__':
        demo.launch(theme=custom_theme, css=custom_css, server_name="0.0.0.0", server_port=7860, share=False, allowed_paths=[tempfile.gettempdir(), str(BASE_DIR)])
