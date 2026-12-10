"""
app.py - Optimization of Wideband Antenna Using Machine Learning (v7)

What the dashboard does
  * You enter a target frequency (1-10 GHz).
  * It finds the best simulated design at that frequency (lowest S11 or highest
    gain among designs that reach S11 < -10 dB) and shows its dimensions,
    performance and real operating bandwidth, all taken from 420K HFSS rows.
  * Trend plots, dataset facts and the trained model's test scores (meta.json)
    are on the other tabs.
  * The Gradient Boosting model from train_model.py is trained separately.
    This app displays its scores but does not call it.

Files expected next to app.py (a models/ folder is optional for meta.json):
  dataset.csv, models/meta.json, images/antenna.png (or antenna.png)
Run:  streamlit run app.py
"""

import os
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Optimization of Wideband Antenna Using Machine Learning",
    page_icon="📡",
    layout="wide",
)

# ── Constants ────────────────────────────────────────────────────
FREQ, S11, GAIN, DIR = "Freq [GHz]", "dB(S(1,1)) []", "Gain (dBi)", "Directivity (dBi)"
DIMS = [  # column, symbol, name
    ("r1 [mm]", "r1", "Patch radius"),
    ("w3 [mm]", "w3", "Rectangle width"),
    ("h3 [mm]", "h3", "Rectangle height"),
    ("fl [mm]", "fl", "Feed length"),
    ("fw [mm]", "fw", "Feed width"),
    ("pw [mm]", "pw", "Port width"),
    ("pl [mm]", "pl", "Port length"),
]
CFG = [c for c, _, _ in DIMS]
VALID_S11_DB = -10  # a design "works" at a frequency when S11 is below this

# Natural, low-saturation palette (one accent, no gradients)
C_S11, C_GAIN, C_DIR = "#2F6DB5", "#3E8E5A", "#B8742A"
C_MARK, C_GRID, C_MUTED = "#B3261E", "#E7E9E4", "#8A8F88"
PLOT_FONT = dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", size=13, color="#1E2420")

PRESETS = {
    "Custom": None,
    "GPS L5 (1.176 GHz)": 1.176,
    "GPS L1 (1.575 GHz)": 1.575,
    "LTE band 3 (1.80 GHz)": 1.80,
    "Wi-Fi / Bluetooth (2.45 GHz)": 2.45,
    "5G mid-band (3.50 GHz)": 3.50,
    "Wi-Fi 5 GHz (5.50 GHz)": 5.50,
    "Wi-Fi 6E (6.00 GHz)": 6.00,
    "X-band marine radar (9.40 GHz)": 9.40,
}

# Typical uses by sub-band. Allocations differ by country.
SERVICES = [
    (1.0, 1.2, "Aeronautical navigation and GPS L5", [
        "Aeronautical navigation and surveillance (DME, secondary radar, ADS-B near 1.03 and 1.09 GHz)",
        "GPS L5 (1.176 GHz)"]),
    (1.2, 1.6, "Satellite navigation", [
        "GPS L2 (1.227 GHz) and GPS L1 (1.575 GHz)",
        "Galileo E6 and E1 signals",
        "GLONASS L2 (about 1.25 GHz)"]),
    (1.6, 2.0, "Mobile and satellite phones", [
        "LTE band 3 (1.8 GHz)",
        "UMTS and PCS near 1.9 GHz",
        "Iridium satellite phones (1.616 to 1.626 GHz)"]),
    (2.0, 2.7, "ISM band and mobile broadband", [
        "Wi-Fi and Bluetooth (2.4 GHz)",
        "Zigbee (2.4 GHz)",
        "UMTS near 2.1 GHz, LTE near 2.3 and 2.6 GHz"]),
    (2.7, 3.5, "Radar and early 5G mid-band", [
        "Weather and air-traffic radar (S-band, about 2.7 to 3.0 GHz)",
        "5G mid-band from 3.3 GHz"]),
    (3.5, 4.5, "5G mid-band and satellite downlink", [
        "5G n78 (3.3 to 3.8 GHz) and n77 (3.3 to 4.2 GHz)",
        "C-band satellite downlink (3.7 to 4.2 GHz)"]),
    (4.5, 5.5, "Wi-Fi and 5G", [
        "Wi-Fi 5 GHz (about 5.15 to 5.85 GHz)",
        "5G n79 (4.4 to 5.0 GHz)"]),
    (5.5, 7.0, "Wi-Fi 6E and satellite uplink", [
        "Wi-Fi 6E (5.925 to 7.125 GHz, where permitted)",
        "C-band satellite uplink (5.925 to 6.425 GHz)",
        "Vehicle communication (5.9 GHz) and microwave backhaul"]),
    (7.0, 8.5, "Satellite links and deep space", [
        "X-band military satellite links (7.25 to 8.4 GHz)",
        "Earth-observation downlinks (8.025 to 8.4 GHz)",
        "Deep-space downlink (about 8.4 GHz)"]),
    (8.5, 10.01, "Radar", [
        "Marine navigation radar (9.3 to 9.5 GHz)",
        "Airborne weather radar (about 9.3 GHz)",
        "Synthetic-aperture radar satellites (about 9.6 GHz)"]),
]

# ── Page style: plain and neutral ────────────────────────────────
st.markdown(
    """
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1 {font-size: 2.1rem !important; line-height: 1.2 !important; font-weight: 650 !important;}
h2, h3 {font-weight: 600 !important;}
button[data-baseweb="tab"] {font-size: 1.02rem;}
</style>
""",
    unsafe_allow_html=True,
)


# ── Loading ──────────────────────────────────────────────────────
def find_file(*candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


@st.cache_data(show_spinner="Loading simulation data...")
def load_dataset(path):
    df = pd.read_csv(path)
    df["design_id"] = df.groupby(CFG, sort=False).ngroup()
    return df


@st.cache_data
def load_meta(path):
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def build_indexes(_df):
    return (
        _df.groupby(FREQ).indices,        # frequency -> row positions
        _df.groupby("design_id").indices,  # design -> row positions
    )


@st.cache_resource
def build_matrices(_df):
    """S11 and gain as (design x frequency) arrays; design ids are 0..N-1."""
    s11 = _df.pivot(index="design_id", columns=FREQ, values=S11).to_numpy()
    gain = _df.pivot(index="design_id", columns=FREQ, values=GAIN).to_numpy()
    return s11, gain


@st.cache_data(show_spinner=False)
def build_summary(_df):
    """Per-frequency statistics over the designs that reach S11 < -10 dB."""
    valid = _df[_df[S11] < VALID_S11_DB]
    grp = valid.groupby(FREQ)
    summ = grp.agg(
        valid_n=(S11, "size"),
        s11_best=(S11, "min"), s11_med=(S11, "median"),
        gain_best=(GAIN, "max"), gain_med=(GAIN, "median"),
        dir_best=(DIR, "max"), dir_med=(DIR, "median"),
    )
    dim_stats = grp[CFG].agg(["mean", "min", "max"])
    all_f = np.sort(_df[FREQ].unique())
    summ = summ.reindex(all_f)
    summ["valid_n"] = summ["valid_n"].fillna(0)
    return summ, dim_stats.reindex(all_f)


data_path = find_file("dataset.csv", "data/dataset.csv")
if data_path is None:
    st.error("dataset.csv was not found. Put it in the same folder as app.py and reload.")
    st.stop()

df = load_dataset(data_path)
idx_by_freq, idx_by_design = build_indexes(df)
summ, dim_stats = build_summary(df)
S_MAT, G_MAT = build_matrices(df)
FREQS = np.sort(df[FREQ].unique())
N_ROWS, N_FREQS = len(df), len(FREQS)
N_DESIGNS = int(df["design_id"].nunique())

meta_path = find_file("models/meta.json", "meta.json")
meta = load_meta(meta_path) if meta_path else None
IMG = find_file("images/antenna.png", "antenna.png")


# ── Helpers ──────────────────────────────────────────────────────
def nearest_freq(f):
    return float(FREQS[np.abs(FREQS - f).argmin()])


def letter_band(f):
    return "L-band" if f < 2 else "S-band" if f < 4 else "C-band" if f < 8 else "X-band"


def services_for(f):
    for lo, hi, title, items in SERVICES:
        if lo <= f < hi:
            return title, items
    return SERVICES[-1][2], SERVICES[-1][3]


def qualifying_designs(rows_f, min_gain):
    """Designs with S11 < -10 dB, and the subset that also has gain >= min_gain."""
    valid = rows_f[rows_f[S11] < VALID_S11_DB]
    return valid, valid[valid[GAIN] >= min_gain]


def add_bandwidth(sub, f_sim):
    """Add the continuous operating bandwidth (GHz) around f_sim for each design."""
    sub = sub.copy()
    k = int(np.abs(FREQS - f_sim).argmin())
    ok = S_MAT[sub["design_id"].to_numpy()] < VALID_S11_DB
    left = np.cumprod(ok[:, k::-1], axis=1).sum(axis=1)
    right = np.cumprod(ok[:, k:], axis=1).sum(axis=1)
    sub["bw_ghz"] = (left + right - 2) * float(FREQS[1] - FREQS[0])
    return sub


def rank_designs(cand, rule):
    if rule == "Widest bandwidth":
        return cand.sort_values(["bw_ghz", GAIN], ascending=False)
    if rule == "Lowest S11":
        return cand.sort_values(S11)
    return cand.sort_values(GAIN, ascending=False)


def operating_band(curve, f_sim):
    """Contiguous frequency range around f_sim where S11 stays below -10 dB."""
    f = curve[FREQ].to_numpy()
    ok = curve[S11].to_numpy() < VALID_S11_DB
    i = int(np.abs(f - f_sim).argmin())
    if not ok[i]:
        return None
    lo = hi = i
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(f) - 1 and ok[hi + 1]:
        hi += 1
    f_lo, f_hi = float(f[lo]), float(f[hi])
    centre = (f_lo + f_hi) / 2
    return dict(f_lo=f_lo, f_hi=f_hi, bw=f_hi - f_lo,
                frac=100 * (f_hi - f_lo) / centre,
                cut_low=(lo == 0), cut_high=(hi == len(f) - 1))


def style(fig, height, x_title=True):
    fig.update_layout(
        template="plotly_white", height=height, font=PLOT_FONT,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.14, x=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor=C_GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=C_GRID, zeroline=False)
    if x_title:
        fig.update_xaxes(title_text="Frequency (GHz)")
    return fig


def mark_frequency(fig, f, rows_cols):
    for r, c in rows_cols:
        fig.add_vline(x=f, line_dash="dash", line_color=C_MARK, line_width=1.5, row=r, col=c)


def design_curve_figure(curve, f_sim, band):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("S11 (dB)", "Gain (dBi)", "Directivity (dBi)"))
    for col, (name, color) in enumerate([(S11, C_S11), (GAIN, C_GAIN), (DIR, C_DIR)], 1):
        fig.add_trace(go.Scatter(x=curve[FREQ], y=curve[name], mode="lines",
                                 line=dict(color=color, width=2.2), showlegend=False), row=1, col=col)
        if band and band["bw"] > 0:
            fig.add_vrect(x0=band["f_lo"], x1=band["f_hi"], fillcolor=C_S11,
                          opacity=0.08, line_width=0, row=1, col=col)
    fig.add_hline(y=VALID_S11_DB, line_dash="dot", line_color=C_MUTED, row=1, col=1,
                  annotation_text="-10 dB", annotation_position="bottom right")
    mark_frequency(fig, f_sim, [(1, 1), (1, 2), (1, 3)])
    return style(fig, 380)


def best_curves_figure(f_sim):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("S11 (dB)", "Gain (dBi)", "Directivity (dBi)"))
    specs = [("s11_best", "s11_med", C_S11), ("gain_best", "gain_med", C_GAIN), ("dir_best", "dir_med", C_DIR)]
    for col, (best, avg, color) in enumerate(specs, 1):
        fig.add_trace(go.Scatter(x=summ.index, y=summ[best], mode="lines", line=dict(color=color, width=2.4),
                                 name="Best valid design", showlegend=(col == 1)), row=1, col=col)
        fig.add_trace(go.Scatter(x=summ.index, y=summ[avg], mode="lines", line=dict(color=color, width=1.6, dash="dot"),
                                 name="Median of valid designs", showlegend=(col == 1)), row=1, col=col)
    fig.add_hline(y=VALID_S11_DB, line_dash="dot", line_color=C_MUTED, row=1, col=1)
    mark_frequency(fig, f_sim, [(1, 1), (1, 2), (1, 3)])
    return style(fig, 380)


def coverage_figure(f_sim):
    share = 100 * summ["valid_n"] / N_DESIGNS
    fig = go.Figure(go.Scatter(x=summ.index, y=share, mode="lines", line=dict(color=C_S11, width=2.2),
                               fill="tozeroy", fillcolor="rgba(47,109,181,0.10)", showlegend=False))
    fig.add_vline(x=f_sim, line_dash="dash", line_color=C_MARK, line_width=1.5)
    fig.update_yaxes(title_text=f"Designs with S11 < {VALID_S11_DB} dB (%)", rangemode="tozero")
    return style(fig, 320)


def dimension_figure(f_sim):
    titles = [f"{name} ({sym}, mm)" for _, sym, name in DIMS]
    fig = make_subplots(rows=2, cols=4, subplot_titles=titles, horizontal_spacing=0.06, vertical_spacing=0.16)
    for i, (col, _, _) in enumerate(DIMS):
        r, c = i // 4 + 1, i % 4 + 1
        fig.add_trace(go.Scatter(x=dim_stats.index, y=dim_stats[(col, "max")], mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"), row=r, col=c)
        fig.add_trace(go.Scatter(x=dim_stats.index, y=dim_stats[(col, "min")], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(47,109,181,0.16)",
                                 showlegend=False, hoverinfo="skip"), row=r, col=c)
        fig.add_trace(go.Scatter(x=dim_stats.index, y=dim_stats[(col, "mean")], mode="lines",
                                 line=dict(color=C_S11, width=2), showlegend=False), row=r, col=c)
        fig.add_vline(x=f_sim, line_dash="dash", line_color=C_MARK, line_width=1.2, row=r, col=c)
    style(fig, 560, x_title=False)
    fig.update_xaxes(title_text="GHz", row=2)
    return fig


def r2_figure():
    labels = meta["target_labels"]
    keys = meta["all_targets"]
    vals = [meta["r2_per_target"][k] for k in keys]
    colors = [C_GAIN if v >= 0.95 else "#C9A227" if v >= 0.90 else C_MARK for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=[labels[k] for k in keys], orientation="h", marker_color=colors,
                           text=[f"{v:.3f}" for v in vals], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[min(-0.25, min(vals) - 0.1), 1.08], title_text="R² on held-out frequencies")
    fig.update_yaxes(autorange="reversed")
    style(fig, 520, x_title=False)
    fig.update_layout(margin=dict(l=10, r=40, t=20, b=10))
    return fig


def sweep_points(mode, start, end, value):
    if end <= start:
        return None
    if mode == "Linear step":
        n = int(round((end - start) / value)) + 1
        return n, value
    n = int(value)
    return n, (end - start) / (n - 1)


def build_csv(f_in, f_sim, rule, min_gain, row, band, n_valid, n_total, sweep):
    rows = [
        ("Target frequency", f"{f_in:.3f}", "GHz"),
        ("Nearest simulated frequency", f"{f_sim:.2f}", "GHz"),
        ("Selection rule", rule, ""),
        ("Minimum gain filter", f"{min_gain:.1f}", "dBi"),
        ("Designs considered", f"{n_valid} of {n_total}", ""),
    ]
    for col, sym, name in DIMS:
        rows.append((f"{name} ({sym})", f"{row[col]:.3f}", "mm"))
    rows += [
        ("S11", f"{row[S11]:.2f}", "dB"),
        ("Gain", f"{row[GAIN]:.2f}", "dBi"),
        ("Directivity", f"{row[DIR]:.2f}", "dBi"),
    ]
    if band:
        rows += [
            ("Operating band start (S11 < -10 dB)", f"{band['f_lo']:.2f}", "GHz"),
            ("Operating band end (S11 < -10 dB)", f"{band['f_hi']:.2f}", "GHz"),
            ("Fractional bandwidth", f"{band['frac']:.1f}", "%"),
        ]
    if sweep:
        rows += [("HFSS sweep start", f"{sweep['start']:.3f}", "GHz"),
                 ("HFSS sweep end", f"{sweep['end']:.3f}", "GHz"),
                 ("HFSS sweep points", str(sweep["n"]), "")]
    rows.append(("Note", "Simulation-based values. Verify in HFSS before real use.", ""))
    return pd.DataFrame(rows, columns=["Item", "Value", "Unit"]).to_csv(index=False).encode("utf-8")


# ── Header ───────────────────────────────────────────────────────
st.title("Optimization of Wideband Antenna Using Machine Learning")
st.write(
    "Choose a target frequency between 1 and 10 GHz. The tool finds the best simulated "
    "circular-patch antenna for it and shows its dimensions, S11, gain, directivity and "
    "the frequency range over which it stays matched."
)
st.caption(
    f"Built from {N_ROWS:,} HFSS simulation rows: {N_DESIGNS:,} antenna designs, each simulated at "
    f"{N_FREQS} frequencies from {FREQS.min():.0f} to {FREQS.max():.0f} GHz."
)

tab_tool, tab_trends, tab_model = st.tabs(["Design tool", "Performance trends", "Model and data"])

# ═════════════ TAB 1: DESIGN TOOL ═════════════
with tab_tool:
    st.session_state.setdefault("freq", 2.45)
    st.session_state.setdefault("preset", "Custom")

    def apply_preset():
        value = PRESETS[st.session_state.preset]
        if value is not None:
            st.session_state.freq = value

    def mark_custom():
        st.session_state.preset = "Custom"

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1, 1.2, 0.9], gap="large")
        with c1:
            st.selectbox("Common bands", list(PRESETS), key="preset", on_change=apply_preset)
        with c2:
            st.number_input("Target frequency (GHz)", min_value=1.0, max_value=10.0, step=0.05,
                            format="%.3f", key="freq", on_change=mark_custom)
        with c3:
            rule = st.selectbox(
                "Pick the design with", ["Highest gain", "Widest bandwidth", "Lowest S11"], key="rule",
                help="Highest gain: strongest radiation. Widest bandwidth: stays below -10 dB over the "
                     "largest range around the target. Lowest S11: best impedance match, but this can "
                     "choose designs that barely radiate.")
        with c4:
            min_gain = st.number_input("Minimum gain (dBi)", min_value=-10.0, max_value=9.0, value=0.0,
                                       step=0.5, format="%.1f", key="min_gain",
                                       help="Designs below this gain are ignored.")

    f_in = float(st.session_state.freq)
    f_sim = nearest_freq(f_in)
    rows_f = df.iloc[idx_by_freq[f_sim]]
    valid, cand = qualifying_designs(rows_f, min_gain)
    relaxed = cand.empty and not valid.empty   # nothing meets the gain filter
    rule_used = rule

    if valid.empty:
        st.warning(f"No simulated design reaches S11 below {VALID_S11_DB} dB at {f_sim:.2f} GHz. "
                   "Try a nearby frequency.")
    else:
        if relaxed:
            cand, rule_used = valid, "Highest gain"
        cand = add_bandwidth(cand, f_sim)
        ranked = rank_designs(cand, rule_used)
        row = ranked.iloc[0]
        if relaxed:
            st.warning(f"No design reaches a gain of {min_gain:.1f} dBi at {f_sim:.2f} GHz while keeping "
                       f"S11 below {VALID_S11_DB} dB. Showing the highest-gain design that still does "
                       f"({row[GAIN]:.2f} dBi). Lower the minimum gain to remove this message.")
        curve = df.iloc[idx_by_design[int(row["design_id"])]].sort_values(FREQ)
        band = operating_band(curve, f_sim)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("S11 at target", f"{row[S11]:.2f} dB", border=True,
                  help="Below -10 dB means less than 10% of the power is reflected.")
        m2.metric("Gain", f"{row[GAIN]:.2f} dBi", border=True)
        m3.metric("Directivity", f"{row[DIR]:.2f} dBi", border=True)
        m4.metric("Fractional bandwidth", f"{band['frac']:.0f} %" if band else "n/a", border=True,
                  help="Width of the continuous range around the target where S11 stays below -10 dB, "
                       "divided by its centre frequency.")
        st.caption(
            f"Values are for the nearest simulated frequency, {f_sim:.2f} GHz (grid step 0.05 GHz). "
            f"At this frequency {len(valid):,} of {len(rows_f):,} designs reach S11 below "
            f"{VALID_S11_DB} dB" + ("." if relaxed else f", and {len(cand):,} of those also have gain of at least {min_gain:.1f} dBi.")
        )
        if row[GAIN] < 0:
            st.warning("This design is well matched (low S11) but radiates poorly: its gain is below 0 dBi. "
                       "A low S11 alone does not make a good antenna. Raise the minimum gain to avoid such designs.")

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            with st.container(border=True):
                st.subheader("Dimensions of the selected design")
                stats = cand[CFG].agg(["mean", "min", "max"])
                dim_table = pd.DataFrame({
                    "Parameter": [n for _, _, n in DIMS],
                    "Symbol": [s for _, s, _ in DIMS],
                    "Selected (mm)": [row[c] for c in CFG],
                    "Mean of considered (mm)": [stats.loc["mean", c] for c in CFG],
                    "Min (mm)": [stats.loc["min", c] for c in CFG],
                    "Max (mm)": [stats.loc["max", c] for c in CFG],
                })
                fmt = {c: st.column_config.NumberColumn(format="%.2f") for c in dim_table.columns[2:]}
                st.dataframe(dim_table, hide_index=True, width="stretch", column_config=fmt)
                st.caption("Selected is a real simulated design. The mean, min and max describe all designs considered "
                           "at this frequency. A mean is not guaranteed to be a working design.")
        with right:
            with st.container(border=True):
                st.subheader("Antenna geometry")
                if IMG:
                    st.image(IMG, width="stretch")
                else:
                    st.info("Add antenna.png (or images/antenna.png) to show the geometry diagram here.")

        with st.container(border=True):
            st.subheader("How the selected design behaves from 1 to 10 GHz")
            st.plotly_chart(design_curve_figure(curve, f_sim, band), theme=None, width="stretch",
                            key="design_curves")
            if band:
                text = (f"The design stays below {VALID_S11_DB} dB from {band['f_lo']:.2f} to "
                        f"{band['f_hi']:.2f} GHz, a width of {band['bw']:.2f} GHz "
                        f"({band['frac']:.0f}% fractional bandwidth). Measured on a 0.05 GHz grid.")
                if band["cut_low"] or band["cut_high"]:
                    text += " The band reaches the edge of the simulated range, so it may be wider in practice."
                st.caption(text)
            st.caption("Dashed red line: target frequency. Shaded area: operating band.")

        with st.container(border=True):
            title, items = services_for(f_sim)
            st.subheader(f"Where this frequency is used: {letter_band(f_sim)}, {title.lower()}")
            st.write(f"Free-space wavelength is about {299.79 / f_sim:.1f} mm at {f_sim:.2f} GHz.")
            st.markdown("\n".join(f"- {t}" for t in items))
            st.caption("Allocations differ by country. Ultra-wideband devices use 3.1 to 10.6 GHz in the US. "
                       "Check local regulations before designing for a service.")

        with st.expander("Top 10 designs at this frequency"):
            top = ranked.head(10)[["design_id", S11, GAIN, DIR, "bw_ghz"] + CFG].reset_index(drop=True)
            top.insert(0, "Rank", range(1, len(top) + 1))
            top = top.rename(columns={"design_id": "Design #", S11: "S11 (dB)", GAIN: "Gain (dBi)",
                                      DIR: "Directivity (dBi)",
                                      "bw_ghz": "Bandwidth (GHz)"})
            st.dataframe(top, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f")
                                        for c in top.columns if c not in ("Rank", "Design #")})
            st.download_button("Download top 10 (CSV)", top.to_csv(index=False).encode("utf-8"),
                               file_name=f"top10_{f_sim:.2f}GHz.csv", mime="text/csv")

        with st.expander("HFSS sweep helper"):
            st.caption("Work out the frequency sweep to enter in HFSS. This dataset used 1.00 to 10.00 GHz "
                       "in 0.05 GHz steps (181 points).")
            s1, s2, s3, s4 = st.columns(4)
            sw_mode = s1.selectbox("Distribution", ["Linear step", "Linear count"], key="sw_mode")
            sw_start = s2.number_input("Start (GHz)", 0.1, 20.0, 1.0, 0.1, format="%.2f", key="sw_start")
            sw_end = s3.number_input("End (GHz)", 0.2, 30.0, 10.0, 0.1, format="%.2f", key="sw_end")
            if sw_mode == "Linear step":
                sw_val = s4.number_input("Step (GHz)", 0.001, 2.0, 0.05, 0.005, format="%.3f", key="sw_step")
            else:
                sw_val = s4.number_input("Points", 2, 5000, 181, 1, key="sw_count")
            result = sweep_points(sw_mode, sw_start, sw_end, sw_val)
            sweep = None
            if result is None:
                st.warning("End frequency must be greater than start.")
            else:
                n, step = result
                sweep = dict(start=sw_start, end=sw_end, n=n)
                st.write(f"{n} points from {sw_start:.2f} to {sw_end:.2f} GHz, step {step:.4f} GHz.")

        st.download_button("Download selected design (CSV)",
                           build_csv(f_in, f_sim, rule_used + (" (gain filter not met, relaxed)" if relaxed else ""), min_gain, row, band, len(cand), len(rows_f), sweep),
                           file_name=f"antenna_{f_sim:.2f}GHz.csv", mime="text/csv")

# ═════════════ TAB 2: PERFORMANCE TRENDS ═════════════
with tab_trends:
    f_mark = nearest_freq(float(st.session_state.freq))
    with st.container(border=True):
        st.subheader("Best achievable performance across the band")
        st.plotly_chart(best_curves_figure(f_mark), theme=None, width="stretch", key="best_curves")
        st.caption("Solid line: best value among designs with S11 below -10 dB. Dotted line: median of those "
                   "designs (the median is used because a few designs have extreme negative gain). Dashed red line: the frequency chosen on the Design tool tab.")
    with st.container(border=True):
        st.subheader("How many designs work at each frequency")
        st.plotly_chart(coverage_figure(f_mark), theme=None, width="stretch", key="coverage")
        st.caption(f"Share of the {N_DESIGNS:,} designs that reach S11 below {VALID_S11_DB} dB. "
                   "Frequencies where this share is low are harder to design for.")
    with st.container(border=True):
        st.subheader("How the dimensions change with frequency")
        st.plotly_chart(dimension_figure(f_mark), theme=None, width="stretch", key="dim_trends")
        st.caption("Line: mean of valid designs. Shaded band: minimum to maximum among valid designs.")

# ═════════════ TAB 3: MODEL AND DATA ═════════════
with tab_model:
    valid_share = 100 * (df[S11] < VALID_S11_DB).mean()
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Simulation rows", f"{N_ROWS:,}", border=True)
    d2.metric("Antenna designs", f"{N_DESIGNS:,}", border=True)
    d3.metric("Frequencies", f"{N_FREQS}", border=True, help="0.05 GHz steps from 1 to 10 GHz")
    d4.metric("Rows with S11 < -10 dB", f"{valid_share:.0f} %", border=True)

    with st.container(border=True):
        st.subheader("Design space explored in HFSS")
        designs = df.drop_duplicates("design_id")
        space = pd.DataFrame({
            "Parameter": [n for _, _, n in DIMS],
            "Symbol": [s for _, s, _ in DIMS],
            "Min (mm)": [designs[c].min() for c in CFG],
            "Max (mm)": [designs[c].max() for c in CFG],
            "Distinct values": [int(designs[c].nunique()) for c in CFG],
            "Values tried (mm)": [", ".join(f"{v:g}" for v in sorted(designs[c].unique()))
                                  if designs[c].nunique() <= 10 else "more than 10 values" for c in CFG],
        })
        st.dataframe(space, hide_index=True, width="stretch",
                     column_config={"Min (mm)": st.column_config.NumberColumn(format="%.2f"),
                                    "Max (mm)": st.column_config.NumberColumn(format="%.2f")})
        st.caption("The sweep tried only a few values for some parameters, so recommendations are limited "
                   "to this design space.")

    with st.container(border=True):
        st.subheader("Why S11 alone is not enough")
        valid_mask = (df[S11] < VALID_S11_DB).to_numpy()
        neg_share = 100 * (df.loc[valid_mask, GAIN] < 0).mean()
        match_all = (S_MAT < VALID_S11_DB).all(axis=1)
        st.write(
            f"{neg_share:.0f}% of the rows that reach S11 below {VALID_S11_DB} dB have negative gain, "
            f"and {int(match_all.sum()):,} designs stay below {VALID_S11_DB} dB at every simulated frequency "
            f"(median gain {np.median(G_MAT[match_all]):.1f} dBi). A design can be well matched and still "
            "radiate poorly, so the design tool defaults to highest gain and lets you set a minimum gain."
        )

    with st.container(border=True):
        st.subheader("How the model was built")
        st.markdown(
            f"""
1. Load the HFSS simulation data ({N_ROWS:,} rows).
2. Keep rows with S11 below {VALID_S11_DB} dB, the designs that work at that frequency.
3. Summarise each of the {N_FREQS} frequencies: mean dimensions, plus best, average and worst S11, gain and directivity.
4. Split the {N_FREQS} frequency summaries 85% / 15% at random and standardise the frequency input.
5. Train a Gradient Boosting regressor (500 trees, depth 6, learning rate 0.05) for 16 outputs: 7 dimensions and 9 performance values.
6. Score on the held-out 15%.
"""
        )

    if meta:
        with st.container(border=True):
            st.subheader("Model test scores")
            n_test = int(np.ceil(0.15 * N_FREQS))
            r2 = meta["r2_per_target"]
            dim_r2 = [r2[k] for k in meta["dim_targets"]]
            gd_r2 = [v for k, v in r2.items() if k.startswith(("gain", "dir"))]
            k1, k2, k3 = st.columns(3)
            k1.metric("Overall R²", f"{meta['r2_overall']:.3f}", border=True)
            k2.metric("Dimensions R²", f"{min(dim_r2):.3f} to {max(dim_r2):.3f}", border=True)
            k3.metric("Gain and directivity R²", f"{min(gd_r2):.3f} or higher", border=True)
            st.plotly_chart(r2_figure(), theme=None, width="stretch", key="r2_bars")
            st.caption(
                f"Scores come from {n_test} held-out frequencies. Maximum S11 scores below zero because the "
                f"-10 dB filter keeps it almost constant, so there is little to predict. This lowers the overall score."
            )

    with st.container(border=True):
        st.subheader("Limits to keep in mind")
        st.markdown(
            """
- The test split is random across frequencies, so it measures interpolation between simulated frequencies, not accuracy on new antenna designs.
- Everything shown is simulation data. No fabricated or measured results are included.
- The design tool selects real simulated designs. The trained model is not called by this dashboard.
- Dimensions averaged over many valid designs are not guaranteed to form a working antenna.
- Frequency is the only input to this tool. Substrate and other setup choices are not options here.
"""
        )

st.divider()
st.caption("Simulation-based starting points. Verify in HFSS and measure a prototype before real use.")
