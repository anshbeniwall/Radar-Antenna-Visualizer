"""
Surveillance Radar Antenna Pattern Visualizer
=============================================
DRDO Summer Internship Project

Run:
    pip install streamlit numpy matplotlib
    streamlit run radar_ui_app.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Radar Antenna Pattern Visualizer",
    page_icon="📡",
    layout="wide",
)

# ── Constants ────────────────────────────────────────────────────
PATTERNS = ["Omnidirectional", "Sinc (sin x / x)", "Cosecant-Squared", "Gaussian"]

COLORS = {
    "Omnidirectional":    "#38bdf8",
    "Sinc (sin x / x)":  "#f59e0b",
    "Cosecant-Squared":   "#34d399",
    "Gaussian":           "#f472b6",
}

EQUATIONS = {
    "Omnidirectional":   "E(θ) = E₀ · G",
    "Sinc (sin x / x)": "sinc(u),  u = (πL/λ)·sinθ",
    "Cosecant-Squared":  "E ∝ csc(θ),  θ₁=5°  θ₂=35°",
    "Gaussian":          "exp(−2.7726·(θ/θ_HPBW)²)",
}


# ── Pattern math ─────────────────────────────────────────────────
def compute_pattern(name: str, theta_deg: np.ndarray, gain_db: float) -> np.ndarray:
    """Return |E(θ)| normalised to peak=1, then scaled by linear gain."""
    θ = theta_deg.astype(float)
    θ_rad = np.deg2rad(θ)

    if name == "Omnidirectional":
        E = np.ones_like(θ)

    elif name == "Sinc (sin x / x)":
        L_lam = 10.0                        # aperture in wavelengths
        u = np.pi * L_lam * np.sin(θ_rad)
        with np.errstate(divide="ignore", invalid="ignore"):
            E = np.where(np.abs(u) < 1e-9, 1.0, np.sin(u) / u)
        E = np.abs(E)

    elif name == "Cosecant-Squared":
        θ1, θ2 = 5.0, 35.0
        θ_pos = np.clip(np.abs(θ), 1e-4, None)
        t1r = np.deg2rad(θ1)
        t2r = np.deg2rad(θ2)
        E = np.empty_like(θ_pos)
        r1 = θ_pos <= θ1
        r2 = (θ_pos > θ1) & (θ_pos <= θ2)
        r3 = θ_pos > θ2
        E[r1] = 1.0
        E[r2] = np.sin(t1r) / np.sin(np.deg2rad(θ_pos[r2]))
        E[r3] = np.sin(t1r) / np.sin(t2r)

    elif name == "Gaussian":
        hpbw = 10.0                         # half-power beamwidth in degrees
        E = np.exp(-2.7726 / hpbw**2 * θ**2)

    else:
        E = np.ones_like(θ)

    # Normalise and apply gain
    peak = np.max(np.abs(E))
    if peak > 0:
        E /= peak
    return E * 10 ** (gain_db / 20.0)


# ── Plot ─────────────────────────────────────────────────────────
def make_plot(v_name, az_name, gain_db, theta_min, theta_max, show_db):
    θ = np.linspace(theta_min, theta_max, 2000)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")

    for pname, ls, role in [(v_name, "-", "Vertical"), (az_name, "--", "Azimuth")]:
        E = compute_pattern(pname, θ, gain_db)
        y = 20 * np.log10(np.clip(E, 1e-6, None)) if show_db else E
        ax.plot(θ, y,
                color=COLORS.get(pname, "#ffffff"),
                linewidth=2.2 if ls == "-" else 1.8,
                linestyle=ls,
                label=f"{role}: {pname}")

    for spine in ax.spines.values():
        spine.set_color("#1e3a5f")
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")
    ax.set_xlabel("Angle  θ  (degrees)", fontsize=10)
    ax.set_ylabel(
        "Electric Field  |E(θ)|  (dB)" if show_db else "Electric Field  |E(θ)|  (linear)",
        fontsize=10,
    )
    ax.set_title("E.F vs Angle", color="#cbd5e1", fontsize=12,
                 fontfamily="monospace", pad=12)
    ax.grid(True, color="#1e3a5f", linewidth=0.6, linestyle="--")
    ax.axvline(0, color="#334155", linewidth=0.8, linestyle=":")
    if show_db:
        ax.set_ylim(bottom=-60)
    ax.legend(fontsize=8.5, facecolor="#111827",
              edgecolor="#1e3a5f", labelcolor="#cbd5e1")
    plt.tight_layout()
    return fig


# ── Derived metrics ───────────────────────────────────────────────
def hpbw(E, theta):
    half = np.max(E) / np.sqrt(2)
    above = theta[E >= half]
    return round(float(above[-1] - above[0]), 2) if len(above) >= 2 else float("nan")


def sll_db(E):
    pk_idx = np.argmax(E)
    left_nulls  = np.where(E[:pk_idx] < 0.01)[0]
    right_nulls = np.where(E[pk_idx:] < 0.01)[0]
    if not len(left_nulls) or not len(right_nulls):
        return float("nan")
    side = np.concatenate([E[:left_nulls[-1]], E[pk_idx + right_nulls[0]:]])
    if not len(side) or np.max(side) < 1e-6:
        return float("nan")
    return round(20 * np.log10(np.max(side) / np.max(E)), 2)


# ── Header ────────────────────────────────────────────────────────
st.markdown("### 📡 DRDO · Surveillance Radar — Antenna Pattern Visualizer")
st.divider()

# ── Layout ────────────────────────────────────────────────────────
left, right = st.columns([1, 2.2], gap="large")

# Left panel ──────────────────────────────────────────────────────
with left:
    st.subheader("Controls")

    v_pattern = st.selectbox("Vertical Antenna", PATTERNS, index=0)
    az_pattern = st.selectbox("Azimuth Antenna",  PATTERNS, index=1)

    st.divider()

    gain_db  = st.number_input("Maximum Gain (dB)", value=0,
                                min_value=-30, max_value=60, step=1)

    c1, c2 = st.columns(2)
    theta_min = c1.number_input("Min θ (°)", value=-90, min_value=-180, max_value=0,  step=5)
    theta_max = c2.number_input("Max θ (°)", value=90,  min_value=1,    max_value=180, step=5)

    show_db  = st.toggle("Show in dB scale", value=False)

    st.divider()
    generate = st.button("⟶  Generate", use_container_width=True, type="primary")

# Right panel ─────────────────────────────────────────────────────
with right:
    st.subheader("Electric Field vs Angle")

    plot_slot    = st.empty()
    metrics_slot = st.empty()

    # Persist last generated state
    if generate:
        st.session_state.update(
            fig_ready=True,
            last_v=v_pattern, last_az=az_pattern,
            last_gain=gain_db, last_tmin=theta_min,
            last_tmax=theta_max, last_db=show_db,
        )

    if st.session_state.get("fig_ready"):
        _v    = st.session_state["last_v"]
        _az   = st.session_state["last_az"]
        _g    = st.session_state["last_gain"]
        _tmin = st.session_state["last_tmin"]
        _tmax = st.session_state["last_tmax"]
        _db   = st.session_state["last_db"]

        fig = make_plot(_v, _az, _g, _tmin, _tmax, _db)
        plot_slot.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Metrics
        θ  = np.linspace(_tmin, _tmax, 2000)
        Ev = compute_pattern(_v,  θ, _g)
        Ea = compute_pattern(_az, θ, _g)

        hv = hpbw(Ev, θ); ha = hpbw(Ea, θ)
        sv = sll_db(Ev);   sa = sll_db(Ea)

        with metrics_slot.container():
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Vertical HPBW",  f"{hv:.1f}°"   if not np.isnan(hv) else "—")
            m2.metric("Azimuth HPBW",   f"{ha:.1f}°"   if not np.isnan(ha) else "—")
            m3.metric("Vertical SLL",   f"{sv:.1f} dB" if not np.isnan(sv) else "—")
            m4.metric("Azimuth SLL",    f"{sa:.1f} dB" if not np.isnan(sa) else "—")

    else:
        plot_slot.info("Select patterns and gain, then press **⟶ Generate**.")

# ── Footer: pattern reference ─────────────────────────────────────
st.divider()
cols = st.columns(4)
for col, name in zip(cols, PATTERNS):
    color = COLORS[name]
    col.markdown(
        f"<span style='color:{color};font-weight:700'>{name}</span><br>"
        f"<code style='font-size:0.75rem'>{EQUATIONS[name]}</code>",
        unsafe_allow_html=True,
    )
import numpy as np
import matplotlib.pyplot as plt 
import numpy as np
