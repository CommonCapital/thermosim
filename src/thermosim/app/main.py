"""Streamlit dashboard for thermosim.

Run with ``thermosim app`` or ``streamlit run src/thermosim/app/main.py``.
Every tab runs the real solvers live with capped sizes; the "Benchmarks"
tab shows the saved results of ``thermosim validate`` when present.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from thermosim import __version__, brownian, entropy, gas, gillespie, heat, ising
from thermosim.app import viz3d
from thermosim.md import make_lj_system, radial_distribution

BLUE, RED, TEAL, GOLD, PURPLE, GREY = "#2a6fdb", "#e4572e", "#17a398", "#f3a712", "#7b4b94", "#5c6670"
ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"

st.set_page_config(page_title="thermosim: microscopic dynamics to thermodynamics", page_icon="🌡️", layout="wide")


def _layout(fig: go.Figure, height: int = 340, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white", legend=dict(orientation="h", y=-0.2), **kw)
    return fig


def metric_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for c, (label, value) in zip(cols, items, strict=False):
        c.metric(label, value)


# ------------------------------------------------------------------- caching
@st.cache_data(show_spinner=False)
def run_gas(n, temperature, t_end, seed, bins, dim):
    box = (20.0, 10.0, 10.0) if dim == 3 else (20.0, 10.0)
    s = gas.initial_state(n, box, temperature, seed=seed)
    snap_t = tuple(np.round(np.linspace(0, t_end, 41), 6))
    r = gas.free_expansion(s, 0.01, int(round(t_end / 0.01)), 10, bins, snapshot_times=snap_t, pressure_after=min(20.0, t_end / 2))
    snaps = {float(k): v for k, v in r.snapshots.items()}
    return r.t, r.n_left, {m: r.entropy[m] for m in bins}, snaps, r.pressure, r.pressure_ideal, box


@st.cache_data(show_spinner=False)
def run_md(n, density, temperature, dt, steps, tau, seed, dim):
    s = make_lj_system(n, density, temperature, dim, seed=seed, thermostat_tau=tau)
    frames = []
    every = max(1, steps // 400)
    frame_every = max(1, (steps // every) // 30)

    def grab(i, sys):
        if i % frame_every == 0:
            frames.append((sys.time, sys.x - sys.box * np.floor(sys.x / sys.box)))

    rec = s.run(dt, steps, every, callback=grab)
    r, g = radial_distribution(s.x, s.box, n_bins=80)
    return rec, r, g, frames, s.box, s.n_rebuilds


@st.cache_data(show_spinner=False)
def run_ising(lsize, temperature, sweeps, seed, start, dim):
    r = ising.simulate(lsize, temperature, sweeps, max(200, sweeps // 5), seed=seed, start=start, dim=dim)
    return r, ising.observables(r)


@st.cache_data(show_spinner=False)
def run_block(n3, alpha, t_end):
    g = np.meshgrid(*[np.linspace(0, 1, n3)] * 3, indexing="ij")
    t0 = 300 + 80 * np.exp(-((g[0] - 0.35) ** 2 + (g[1] - 0.6) ** 2 + (g[2] - 0.5) ** 2) / 0.01)
    t0 += 50 * np.exp(-((g[0] - 0.7) ** 2 + (g[1] - 0.3) ** 2 + (g[2] - 0.35) ** 2) / 0.006)
    for k in range(3):
        for edge in (0, -1):
            idx = [slice(None)] * 3
            idx[k] = edge
            t0[tuple(idx)] = 300.0
    return heat.solve_3d(t0, (1.0, 1.0, 1.0), alpha, t_end, n_frames=12)


# --------------------------------------------------------------------- header
st.title("thermosim")
st.caption(f"From microscopic dynamics to thermodynamic observables · v{__version__} · MIT · CommonCapital")
st.markdown("All simulations are **3-D** by default (2-D is kept as an option). Drag a 3-D view to rotate it, scroll to zoom, press ▶ to play.")

SECTIONS = ["Ideal gas & entropy", "Molecular dynamics", "Heat equation", "Ising model", "Brownian & Gillespie", "Irreversibility", "Benchmarks"]
# Sidebar navigation renders only the active section: 3-D views get their real size and nothing else is computed.
page = st.sidebar.radio("Section", SECTIONS, key="page")
st.sidebar.caption("3-D views: drag to rotate, scroll to zoom, double-click to reset.")

# ----------------------------------------------------------------- ideal gas
if page == SECTIONS[0]:
    st.subheader("Free expansion into vacuum")
    st.markdown(
        "Non-interacting particles start in the left half of a box. At $t=0$ the partition is removed. "
        "The coarse-grained spatial entropy $H=-\\sum_i p_i\\ln p_i$ with $p_i=n_i/N$ is tracked on $M$ equal-volume bins."
    )
    c0, c1, c2, c3, c4 = st.columns(5)
    dim_gas = 3 if c0.radio("Dimension", ["3-D", "2-D"], horizontal=True, key="gas_dim") == "3-D" else 2
    n_gas = c1.select_slider("Particles N", [50, 100, 200, 500, 1000, 2000], value=500, key="gas_n")
    t_gas = c2.slider("Temperature k_BT/m", 0.25, 4.0, 1.0, 0.25, key="gas_T")
    tend_gas = c3.slider("Duration", 20, 200, 100, 10, key="gas_tend")
    seed_gas = c4.number_input("Seed", 0, 10_000, 0, key="gas_seed")
    bins = (2, 16, 64)
    t, n_left, hs, snaps, p_wall, p_ideal, box = run_gas(n_gas, t_gas, float(tend_gas), int(seed_gas), bins, dim_gas)
    times = sorted(snaps)
    left, right = st.columns([1.25, 1])

    def side_colour(x):
        return np.where(x[:, 0] < box[0] / 2, BLUE, RED)

    if dim_gas == 3:
        fig = viz3d.animated_particles(
            [snaps[k] for k in times], times, box, side_colour, size=2.5 if n_gas > 500 else 3.5,
            extra=[viz3d.partition_plane(box, box[0] / 2)], title=f"3-D box {box[0]:g} × {box[1]:g} × {box[2]:g} (blue: left half, red: right half)",
        )
        left.plotly_chart(fig, width="stretch", key="gas_3d")
        ts = times[-1]
    else:
        ts = left.select_slider("Snapshot time", options=times, value=times[len(times) // 4], key="gas_snap", format_func=lambda v: f"{v:.1f}")
        x = snaps[ts]
        fig = go.Figure()
        side = x[:, 0] < 10
        fig.add_trace(go.Scattergl(x=x[side, 0], y=x[side, 1], mode="markers", marker=dict(size=4, color=BLUE), name="left half"))
        fig.add_trace(go.Scattergl(x=x[~side, 0], y=x[~side, 1], mode="markers", marker=dict(size=4, color=RED), name="right half"))
        fig.add_vline(x=10, line_dash="dot", line_color="black")
        fig.update_xaxes(range=[0, 20], showgrid=False)
        fig.update_yaxes(range=[0, 10], scaleanchor="x", showgrid=False)
        left.plotly_chart(_layout(fig, 330, title=f"Particles at t = {ts:.1f}"), width="stretch")
    fig = go.Figure()
    for m, col in zip(bins, (BLUE, RED, TEAL), strict=False):
        grid = "×".join(str(b) for b in entropy.bins_for(m, dim_gas))
        fig.add_trace(go.Scatter(x=t, y=hs[m] / math.log(m), name=f"M = {m} ({grid})", line=dict(color=col)))
    fig.add_hline(y=1, line_dash="dash")
    right.plotly_chart(_layout(fig, 420, title="H(t) / ln M", xaxis_title="time", yaxis_title="H / ln M"), width="stretch")
    late = n_left[t > t[-1] / 2]
    metric_row(
        [
            ("ΔS thermodynamic / k_B", f"{entropy.ideal_gas_entropy_change(n_gas, 1, 2):.1f}"),
            ("N·ΔH (M=2)", f"{n_gas * (hs[2][t > t[-1] / 2].mean() - hs[2][0]):.1f}"),
            ("late mean occupancy", f"{late.mean():.1f}  (N/2 = {n_gas / 2:g})"),
            ("wall pressure / NkT/V", f"{p_wall / p_ideal:.3f}"),
        ]
    )
    st.info(
        "N ln 2 is the thermodynamic entropy change. The histogram estimator is a coarse-grained statistic of one configuration: "
        "it fluctuates, and with few particles per bin it sits below ln M (finite-N bias)."
    )

# ------------------------------------------------------------------------ MD
if page == SECTIONS[1]:
    st.subheader("Lennard-Jones molecular dynamics (reduced units)")
    st.markdown(
        "$U(r)=4\\varepsilon[(\\sigma/r)^{12}-(\\sigma/r)^6]$, force-shifted at $2.5\\sigma$, velocity Verlet, Verlet neighbour lists (skin $0.3\\sigma$), periodic box. "
        "3-D starts from an FCC crystal and melts."
    )
    c0, c1, c2, c3, c4, c5 = st.columns(6)
    dim_md = 3 if c0.radio("Dimension", ["3-D", "2-D"], horizontal=True, key="md_dim") == "3-D" else 2
    n_opts = [108, 256, 500, 864] if dim_md == 3 else [64, 128, 256, 400]
    n_md = c1.select_slider("Particles", n_opts, value=256, key="md_n")
    rho = c2.slider("Density ρσ^d", 0.1, 0.9, 0.6, 0.05, key="md_rho")
    t_md = c3.slider("Temperature", 0.3, 3.0, 1.0, 0.1, key="md_T")
    dt_md = c4.select_slider("Timestep", [0.001, 0.002, 0.004, 0.006, 0.008], value=0.002, key="md_dt")
    steps_md = c5.select_slider("Steps", [500, 1000, 2000, 5000, 10000], value=2000, key="md_steps")
    thermo = st.toggle("Nose-Hoover thermostat (NVT)", value=False, key="md_nh")
    tau = st.slider("Thermostat time τ (Q = f k_BT τ²)", 0.05, 2.0, 0.1, 0.05, key="md_tau") if thermo else None
    rec, r, g, frames, box, rebuilds = run_md(n_md, rho, t_md, dt_md, steps_md, tau, 1, dim_md)
    e = rec["total"]
    scale = max(abs(e[0]), rec["kinetic"].mean())
    cons = rec["extended"]
    metric_row(
        [
            ("max |ΔE|/scale" if not thermo else "max |ΔH'|/|H'|", f"{np.abs(cons - cons[0]).max() / (scale if not thermo else abs(cons[0])):.2e}"),
            ("mean T (2nd half)", f"{rec['temperature'][len(e) // 2:].mean():.3f}"),
            ("virial pressure", f"{rec['pressure'][len(e) // 2:].mean():.3f}"),
            ("neighbour rebuilds", f"{rebuilds}"),
        ]
    )
    a, b = st.columns([1.3, 1])
    if dim_md == 3:
        zmax = float(box[2])
        fig = viz3d.animated_particles(
            [f for _, f in frames], [t for t, _ in frames], box, lambda x: x[:, 2], size=max(3.0, 90.0 / (n_md ** (1 / 3) * 1.2)),
            title=f"{n_md} atoms in a periodic {box[0]:.2f}³ box (colour = height)",
        )
        for fr in [fig.data[0], *[f.data[0] for f in fig.frames]]:
            fr.marker.update(colorscale="Viridis", cmin=0, cmax=zmax)
        a.plotly_chart(fig, width="stretch", key="md_3d")
    else:
        xw = frames[-1][1]
        fig = go.Figure(go.Scattergl(x=xw[:, 0], y=xw[:, 1], mode="markers", marker=dict(size=8, color=BLUE, line=dict(width=0.5, color="black"))))
        fig.update_xaxes(range=[0, box[0]], showgrid=False)
        fig.update_yaxes(range=[0, box[1]], scaleanchor="x", showgrid=False)
        a.plotly_chart(_layout(fig, 420, title="Final configuration"), width="stretch")
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.28, subplot_titles=("Energies", "g(r)"))
    fig.add_trace(go.Scatter(x=rec["t"], y=rec["kinetic"], name="K", line=dict(color=BLUE)), 1, 1)
    fig.add_trace(go.Scatter(x=rec["t"], y=rec["potential"], name="U", line=dict(color=RED)), 1, 1)
    fig.add_trace(go.Scatter(x=rec["t"], y=rec["total"], name="E", line=dict(color="black")), 1, 1)
    fig.add_trace(go.Scatter(x=r, y=g, name="g(r)", line=dict(color=PURPLE)), 2, 1)
    fig.update_xaxes(title_text="time", row=1, col=1)
    fig.update_xaxes(title_text="r / σ", row=2, col=1)
    b.plotly_chart(_layout(fig, 520), width="stretch")

# ---------------------------------------------------------------------- heat
if page == SECTIONS[2]:
    st.subheader("Heat equation, explicit finite differences")
    st.markdown("$\\partial T/\\partial t=\\alpha\\nabla^2T$, update $T_j\\leftarrow T_j+r(T_{j+1}-2T_j+T_{j-1})$, stable for $r=\\alpha\\Delta t/\\Delta x^2\\le 1/2$.")
    c1, c2, c3, c4 = st.columns(4)
    alpha = c1.select_slider("α (m²/s)", [0.001, 0.005, 0.01, 0.02, 0.05], value=0.01, key="heat_alpha")
    nodes = c2.select_slider("Nodes", [11, 21, 51, 101, 201], value=101, key="heat_nodes")
    r_num = c3.slider("r = αΔt/Δx²", 0.05, 0.6, 0.4, 0.01, key="heat_r")
    t_end_h = c4.slider("t_end (s)", 0.5, 20.0, 1.0, 0.5, key="heat_tend")
    bc = st.radio("Boundaries", ["fixed (300 K)", "insulated"], horizontal=True, key="heat_bc")
    kind = "fixed" if bc.startswith("fixed") else "insulated"
    rod = heat.Rod1D(1.0, nodes, alpha, kind, kind)
    t0 = 300 + 10 * np.sin(np.pi * rod.x) if kind == "fixed" else 300 + 30 * np.exp(-((rod.x - 0.3) ** 2) / 0.005)
    if r_num > 0.5:
        st.warning(f"r = {r_num:.2f} > 1/2: the explicit scheme is unstable. Running anyway to show the blow-up.")
        t0 = t0 + 1e-6 * (-1.0) ** np.arange(rod.n)
    times, frames = rod.solve(t0, t_end_h, r=r_num, n_frames=8, check=False)
    fig = go.Figure()
    for i, (tt, fr) in enumerate(zip(times, frames, strict=False)):
        fig.add_trace(go.Scatter(x=rod.x, y=fr, name=f"t = {tt:.2f} s", line=dict(width=1.5, color=f"rgba(42,111,219,{0.25 + 0.75 * i / max(len(times) - 1, 1)})")))
    if kind == "fixed":
        ex = heat.sine_decay_solution(rod.x, t_end_h, 1.0, alpha, 300, 10)
        fig.add_trace(go.Scatter(x=rod.x[::max(1, nodes // 25)], y=ex[::max(1, nodes // 25)], mode="markers", name="exact", marker=dict(color=RED, symbol="circle-open", size=8)))
        err = heat.relative_l2_error(frames[-1] - 300, ex - 300)
        metric_row([("relative L2 error of T − 300 K", f"{err:.2e}"), ("Δx (m)", f"{rod.dx:.4f}"), ("steps", f"{math.ceil(t_end_h / (r_num * rod.dx**2 / alpha))}")])
    else:
        w = np.full(rod.n, rod.dx)
        w[[0, -1]] *= 0.5
        metric_row([("relative change of total heat", f"{abs(np.dot(w, frames[-1]) / np.dot(w, t0) - 1):.1e}")])
    yr = [295, 345] if r_num <= 0.5 else None
    st.plotly_chart(_layout(fig, 380, xaxis_title="x (m)", yaxis_title="T (K)", yaxis_range=yr), width="stretch")

    st.subheader("3-D block: two hot spots in a 1 m cube, faces held at 300 K")
    st.markdown("Seven-point Laplacian, stable for $\\alpha\\Delta t(1/\\Delta x^2+1/\\Delta y^2+1/\\Delta z^2)\\le 1/2$.")
    d1, d2, d3 = st.columns(3)
    n3 = d1.select_slider("Nodes per side", [21, 31, 41], value=31, key="block_n")
    alpha3 = d2.select_slider("α (m²/s) ", [0.005, 0.01, 0.02], value=0.01, key="block_alpha")
    tend3 = d3.slider("t_end (s) ", 0.5, 5.0, 2.0, 0.5, key="block_tend")
    bt, bf = run_block(n3, alpha3, tend3)
    k = st.select_slider("Time", options=list(range(len(bt))), value=0, key="block_frame", format_func=lambda i: f"{bt[i]:.2f} s")
    a, b = st.columns([1.3, 1])
    a.plotly_chart(viz3d.isosurface(bf[k], (1.0, 1.0, 1.0), 300.0, float(bf[0].max()), title=f"Isosurfaces at t = {bt[k]:.2f} s"), width="stretch", key="block_iso")
    fig = go.Figure(go.Heatmap(z=bf[k][:, :, n3 // 2].T, x=np.linspace(0, 1, n3), y=np.linspace(0, 1, n3), colorscale="Inferno", zmin=300, zmax=float(bf[0].max()), colorbar=dict(title="K")))
    fig.update_yaxes(scaleanchor="x", constrain="domain")
    fig.update_xaxes(constrain="domain")
    b.plotly_chart(_layout(fig, 460, title="Mid-plane z = 0.5 m"), width="stretch", theme=None)
    vol = (1.0 / (n3 - 1)) ** 3
    metric_row([("excess heat ∫(T − 300) dV at t", f"{np.sum(bf[k] - 300) * vol:.4f} K·m³"), ("peak T", f"{bf[k].max():.1f} K")])

# --------------------------------------------------------------------- ising
if page == SECTIONS[3]:
    st.subheader("Ising model, Metropolis Monte Carlo")
    st.markdown("$H=-J\\sum_{\\langle ij\\rangle}s_is_j-h\\sum_i s_i$, accept a flip with $\\min(1,e^{-\\Delta E/k_BT})$; one sweep is $L^d$ attempts. "
                "3-D: simple-cubic lattice, $T_c=4.5115$ (Monte Carlo reference). 2-D: square lattice, exact Onsager $T_c=2.269$.")
    c0, c1, c2, c3, c4 = st.columns(5)
    dim_is = 3 if c0.radio("Dimension", ["3-D", "2-D"], horizontal=True, key="ising_dim") == "3-D" else 2
    tc = ising.critical_temperature(dim_is)
    lsize = c1.select_slider("L", [8, 12, 16, 24] if dim_is == 3 else [8, 16, 32, 64], value=16 if dim_is == 3 else 32, key="ising_L")
    t_is = c2.slider("T (J/k_B)", 1.0, 7.0, round(tc, 2), 0.01, key="ising_T")
    sweeps = c3.select_slider("Sweeps", [500, 1000, 2000, 5000, 10000], value=2000, key="ising_sweeps")
    start = c4.radio("Start", ["up", "random"], horizontal=True, key="ising_start")
    run, obs = run_ising(lsize, t_is, sweeps, 0, start, dim_is)
    items = [("⟨|m|⟩", f"{obs['abs_m']:.3f} ± {obs['abs_m_err']:.3f}"), ("e per spin", f"{obs['e']:.4f}"), ("Binder U4", f"{obs['binder']:.3f}"), ("acceptance", f"{obs['acceptance']:.2f}")]
    if dim_is == 2:
        items += [("exact |m| (L→∞)", f"{float(ising.onsager_magnetisation(t_is)):.3f}"), ("Onsager e", f"{float(ising.onsager_energy(t_is)):.4f}")]
    metric_row(items)
    a, b = st.columns([1.1, 1.2])
    if dim_is == 3:
        a.plotly_chart(viz3d.spins_3d(run["lattice"], title=f"{lsize}³ spins: minority spins shown as cubes"), width="stretch", key="ising_3d")
    else:
        fig = go.Figure(go.Heatmap(z=run["lattice"], colorscale=[[0, "#111"], [1, "#eee"]], showscale=False))
        fig.update_yaxes(scaleanchor="x", showticklabels=False)
        fig.update_xaxes(showticklabels=False)
        a.plotly_chart(_layout(fig, 400, title="Final spins"), width="stretch", theme=None)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    n2 = lsize**dim_is
    fig.add_trace(go.Scatter(y=run["M"] / n2, name="m", line=dict(color=BLUE, width=1)), 1, 1)
    fig.add_trace(go.Scatter(y=run["E"] / n2, name="e", line=dict(color=RED, width=1)), 2, 1)
    fig.update_xaxes(title_text="sweep", row=2, col=1)
    b.plotly_chart(_layout(fig, 420, title="Measurement time series"), width="stretch")
    scan = RESULTS / ("ising_scan_3d" if dim_is == 3 else "ising_scan") / "data.npz"
    if scan.exists():
        with np.load(scan) as z:
            fig = make_subplots(rows=1, cols=3, subplot_titles=("⟨|m|⟩", "heat capacity C", "Binder U4"))
            sizes = sorted(int(k[3:]) for k in z.files if k.startswith("T_L"))
            for lsz, col in zip(sizes, (BLUE, RED, TEAL, GOLD), strict=False):
                fig.add_trace(go.Scatter(x=z[f"T_L{lsz}"], y=z[f"abs_m_L{lsz}"], name=f"L={lsz}", line=dict(color=col)), 1, 1)
                fig.add_trace(go.Scatter(x=z[f"T_L{lsz}"], y=z[f"C_L{lsz}"], name=f"L={lsz}", line=dict(color=col), showlegend=False), 1, 2)
                fig.add_trace(go.Scatter(x=z[f"T_L{lsz}"], y=z[f"binder_L{lsz}"], name=f"L={lsz}", line=dict(color=col), showlegend=False), 1, 3)
            if dim_is == 2:
                tt = np.linspace(1.5, 3.5, 300)
                fig.add_trace(go.Scatter(x=tt, y=ising.onsager_magnetisation(tt), name="exact L→∞", line=dict(color="black", dash="dash")), 1, 1)
            fig.add_vline(x=tc, line_dash="dot")
        st.plotly_chart(_layout(fig, 340, title=f"Saved {dim_is}-D temperature scan"), width="stretch")

# --------------------------------------------------------- brownian/gillespie
if page == SECTIONS[4]:
    a, b = st.columns(2)
    with a:
        st.subheader("Brownian motion")
        st.markdown("$\\Delta\\mathbf r=\\sqrt{2D\\Delta t}\\,\\boldsymbol\\xi$, so $\\langle|\\mathbf r(t)-\\mathbf r(0)|^2\\rangle=2dDt$.")
        d_in = st.slider("D", 0.01, 1.0, 0.1, 0.01, key="bm_D")
        walkers = st.select_slider("Walkers", [100, 500, 2000, 5000], value=2000, key="bm_w")
        tr = brownian.simulate(walkers, 500, 0.01, d_in, 3, seed=0)
        fit = brownian.fit_diffusion(tr, 0.01)
        st.metric("fitted D (3-D)", f"{fit['D']:.4f} ± {fit['D_std']:.4f}", delta=f"{fit['D'] - d_in:+.4f} vs input")
        fig = go.Figure()
        for w, col in zip(range(6), (BLUE, RED, TEAL, GOLD, PURPLE, GREY), strict=False):
            fig.add_trace(go.Scatter3d(x=tr[:, w, 0], y=tr[:, w, 1], z=tr[:, w, 2], mode="lines", line=dict(color=col, width=3), showlegend=False))
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="Six 3-D paths (rotate me)")
        st.plotly_chart(fig, width="stretch", key="bm_3d")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fit["t"], y=fit["msd"], name="MSD", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=fit["t"], y=6 * d_in * fit["t"], name="2dDt (d = 3)", line=dict(color="black", dash="dash")))
        st.plotly_chart(_layout(fig, 300, xaxis_title="time"), width="stretch")
    with b:
        st.subheader("Gillespie SSA")
        st.markdown("Birth-death $\\varnothing\\to X\\to\\varnothing$; waiting time $-\\ln u/\\sum a_i$. Stationary law: Poisson$(k_b/k_d)$.")
        kb = st.slider("birth rate k_b", 1.0, 50.0, 10.0, 1.0, key="ssa_kb")
        kd = st.slider("death rate k_d", 0.2, 5.0, 1.0, 0.1, key="ssa_kd")
        tt, ss = gillespie.ssa(gillespie.birth_death(kb, kd), [0], 400.0 / kd, seed=0)
        n, p = gillespie.time_average_distribution(tt, ss, 400.0 / kd, t_start=10.0 / kd)
        from scipy.stats import poisson

        fig = go.Figure()
        fig.add_trace(go.Bar(x=n, y=p, name="SSA", marker_color=TEAL))
        fig.add_trace(go.Scatter(x=n, y=poisson(kb / kd).pmf(n), name="Poisson", mode="lines+markers", line=dict(color="black")))
        st.plotly_chart(_layout(fig, 320, xaxis_title="copy number"), width="stretch")

# ------------------------------------------------------------ irreversibility
if page == SECTIONS[5]:
    st.subheader("Research question: emergence of irreversibility")
    st.markdown(
        "3-D walled box. Reverse every velocity at time $t_\\mathrm{rev}$ and integrate back for the same time. Exact dynamics would return to the "
        "initial state. Floating-point rounding, amplified by chaotic collisions, decides whether it does."
    )
    from thermosim.experiments.irreversibility import _evolve, _setup

    c1, c2, c3 = st.columns(3)
    n_rev = c1.select_slider("Particles", [32, 108, 256, 500], value=108, key="rev_n")
    frac = c2.slider("t_rev / crossing time", 0.02, 1.0, 0.2, 0.02, key="rev_frac")
    delta = c3.select_slider("Perturbation δ at reversal", [0.0, 1e-12, 1e-9, 1e-6, 1e-3], value=0.0, key="rev_delta")
    if st.button("Run reversal", key="rev_run"):
        res = {}
        for model in ("ideal", "lj"):
            lj, st0, box, e_tot, spacing = _setup(n_rev, 0.3, 1.5, 5, 3)
            steps = max(1, int(round(frac * box[0] / math.sqrt(2 * e_tot / n_rev) / 0.004)))
            x0 = lj.x.copy()
            if model == "lj":
                h1, x_turn, _ = _evolve("lj", lj, 0.004, steps, max(1, steps // 50), [16], box)
                lj.x += delta * np.random.default_rng(7).standard_normal(lj.x.shape)
                lj.v *= -1
                h2, xf, _ = _evolve("lj", lj, 0.004, steps, max(1, steps // 50), [16], box)
            else:
                h1, x1, v1 = _evolve("ideal", st0, 0.004, steps, max(1, steps // 50), [16], box)
                x_turn = x1.copy()
                x1 = x1 + delta * np.random.default_rng(7).standard_normal(x1.shape)
                h2, xf, _ = _evolve("ideal", gas.GasState(x1, -v1, st0.box), 0.004, steps, max(1, steps // 50), [16], box)
            res[model] = (np.concatenate([h1[:, 0], h2[1:, 0]]) / math.log(16), float(np.sqrt(np.mean(np.sum((xf - x0) ** 2, 1))) / spacing), xf, box, x0, x_turn)
        st.session_state["rev_res"] = res
    if "rev_res" in st.session_state:
        res = st.session_state["rev_res"]
        metric_row([(f"{m} return error / spacing", f"{v[1]:.2e}") for m, v in res.items()])
        fig = go.Figure()
        for m, col in (("ideal", BLUE), ("lj", RED)):
            fig.add_trace(go.Scatter(y=res[m][0], name=f"{m} gas", line=dict(color=col)))
        fig.update_layout(xaxis_title="record (forward, then reversed)", yaxis_title="H / ln 16")
        st.plotly_chart(_layout(fig, 320, title="Entropy goes up, then (ideally) back down"), width="stretch")
        _, _, xf, box, x0, x_turn = res["lj"]
        cols = st.columns(3)
        for col, (label, xs) in zip(cols, (("start", x0), ("at reversal", x_turn), ("after return (LJ)", xf)), strict=False):
            fig = go.Figure([viz3d.particle_trace(xs, np.where(x0[:, 0] < box[0] / 4, BLUE, RED), 3.5), viz3d.box_edges(box)])
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), title=label, scene=viz3d.scene(box), showlegend=False)
            col.plotly_chart(fig, width="stretch", key=f"rev3d_{label}")
    img = RESULTS / "irreversibility" / "figures" / "irrev_analysis.png"
    if img.exists():
        st.image(str(img), caption="Saved study (thermosim run configs/irreversibility.yaml)")

# ----------------------------------------------------------------- benchmarks
if page == SECTIONS[6]:
    st.subheader("Benchmark matrix")
    rows = []
    if RESULTS.exists():
        for d in sorted(RESULTS.iterdir()):
            f = d / "summary.json"
            if f.exists():
                s = json.loads(f.read_text())
                for c in s.get("checks", []):
                    rows.append({"run": d.name, "check": c["name"], "measured": f"{c['measured']:.4g}", "threshold": f"{c['comparison']} {c['threshold']:.4g}", "pass": "✅" if c["passed"] else "❌"})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.write("No saved results yet. Run `thermosim validate --report reports/benchmarks.md`.")
