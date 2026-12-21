"""Heat equation, Brownian motion, Ising and Gillespie experiments."""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as st

from thermosim import brownian, gillespie, heat, ising
from thermosim.core import linear_fit
from thermosim.experiments.common import Check, Outcome


# ---------------------------------------------------------------------- heat
def run_heat(cfg: dict) -> Outcome:
    length = cfg.get("length", 1.0)
    alpha = cfg.get("alpha", 0.01)
    base = cfg.get("base_temperature", 300.0)
    amp = cfg.get("amplitude", 10.0)
    t_end = cfg.get("t_end", 1.0)
    nodes = cfg.get("nodes", 101)
    r = cfg.get("r", 0.4)
    out = Outcome()
    rod = heat.Rod1D(length, nodes, alpha)
    x = rod.x
    t0 = base + amp * np.sin(math.pi * x / length)
    times, frames = rod.solve(t0, t_end, r=r, n_frames=10)
    exact = heat.sine_decay_solution(x, t_end, length, alpha, base, amp)
    err_dev = heat.relative_l2_error(frames[-1] - base, exact - base)
    err_abs = heat.relative_l2_error(frames[-1], exact)
    amp_num = float(np.max(frames[-1] - base))
    amp_exact = amp * math.exp(-alpha * math.pi**2 * t_end / length**2)

    # Spatial convergence (at fixed r) and the stability boundary.
    conv = []
    for nn in cfg.get("convergence_nodes", [11, 21, 41, 81, 161]):
        rd = heat.Rod1D(length, nn, alpha)
        _, fr = rd.solve(base + amp * np.sin(math.pi * rd.x / length), t_end, r=r, n_frames=1)
        ex = heat.sine_decay_solution(rd.x, t_end, length, alpha, base, amp)
        conv.append((rd.dx, heat.relative_l2_error(fr[-1] - base, ex - base)))
    conv = np.array(conv)
    order = float(np.polyfit(np.log(conv[:, 0]), np.log(conv[:, 1]), 1)[0])

    stab = []
    rod_s = heat.Rod1D(length, 51, alpha)
    for rr in cfg.get("stability_r", [0.3, 0.45, 0.5, 0.52, 0.6]):
        noisy = base + amp * np.sin(math.pi * rod_s.x / length) + 1e-6 * (-1.0) ** np.arange(rod_s.n)
        _, fr = rod_s.solve(noisy, 10.0, r=rr, n_frames=1, check=False)
        ex = heat.sine_decay_solution(rod_s.x, 10.0, length, alpha, base, amp)
        stab.append((rr, float(np.abs(fr[-1] - ex).max())))
    stab = np.array(stab)

    # Insulated rod: heat is conserved; 2-D plate: product-mode decay.
    rod_i = heat.Rod1D(length, 101, alpha, "insulated", "insulated")
    ti0 = base + 3 * amp * np.exp(-((rod_i.x - 0.3 * length) ** 2) / (0.005 * length**2))
    ti_t, ti_f = rod_i.solve(ti0, cfg.get("insulated_t_end", 20.0), r=r, n_frames=6)
    w = np.full(rod_i.n, rod_i.dx)
    w[[0, -1]] *= 0.5
    heat_drift = float(abs(np.dot(w, ti_f[-1]) - np.dot(w, ti0)) / np.dot(w, ti0))

    # 3-D block with all faces held at the base temperature.
    n3 = cfg.get("block_nodes", 41)
    shape3 = (n3, n3, n3)
    lens3 = (length, length, length)
    g = np.meshgrid(*[np.linspace(0, length, n3)] * 3, indexing="ij")
    block0 = base + 8 * amp * np.exp(-((g[0] - 0.35 * length) ** 2 + (g[1] - 0.6 * length) ** 2 + (g[2] - 0.5 * length) ** 2) / (0.01 * length**2))
    for k in range(3):
        for edge in (0, -1):
            idx = [slice(None)] * 3
            idx[k] = edge
            block0[tuple(idx)] = base
    pt, pf = heat.solve_3d(block0, lens3, alpha, cfg.get("block_t_end", 2.0), n_frames=4)
    mode3, rate3 = heat.product_mode(shape3, lens3, (1, 2, 1))
    _, mf = heat.solve_3d(mode3, lens3, alpha, t_end, n_frames=1)
    mode_err = heat.relative_l2_error(mf[-1], mode3 * math.exp(-alpha * rate3 * t_end))
    conv3 = []
    for nn in cfg.get("block_convergence_nodes", [11, 21, 41]):
        m3, rt = heat.product_mode((nn, nn, nn), lens3, (1, 1, 1))
        _, ff = heat.solve_3d(m3, lens3, alpha, t_end, n_frames=1)
        conv3.append((length / (nn - 1), heat.relative_l2_error(ff[-1], m3 * math.exp(-alpha * rt * t_end))))
    conv3 = np.array(conv3)
    order3 = float(np.polyfit(np.log(conv3[:, 0]), np.log(conv3[:, 1]), 1)[0])
    vol = (length / (n3 - 1)) ** 3
    excess = [float(np.sum(f - base) * vol) for f in pf]

    out.arrays.update(
        x=x, times=times, frames=frames, exact=exact, conv=conv, stability=stab, ins_x=rod_i.x, ins_t=ti_t, ins_frames=ti_f,
        block_t=pt, block_frames=pf, block_excess_heat=np.array(excess), conv3=conv3,
    )
    out.summary = {
        "rel_L2_error_of_deviation": err_dev,
        "rel_L2_error_of_temperature": err_abs,
        "amplitude_numeric": amp_num,
        "amplitude_exact": amp_exact,
        "dx": rod.dx,
        "r": r,
        "spatial_order": order,
        "convergence": conv.tolist(),
        "stability_scan_max_error": stab.tolist(),
        "insulated_heat_relative_drift": heat_drift,
        "block3d_mode_rel_L2_error": mode_err,
        "block3d_spatial_order": order3,
        "block3d_convergence": conv3.tolist(),
        "block3d_nodes": n3,
    }
    out.checks += [
        Check("heat rod: relative L2 error of T - 300 K at t = 1 s", err_dev, 0.01),
        Check("heat rod: spatial order of accuracy (expect 2)", abs(order - 2.0), 0.3),
        Check("heat rod, insulated: relative change of total heat", heat_drift, 1e-10),
        Check("heat block 3-D: product-mode (1,2,1) relative L2 error at t = 1 s", mode_err, 0.01),
        Check("heat block 3-D: spatial order of accuracy (expect 2)", abs(order3 - 2.0), 0.3),
        Check("heat rod: r = 0.6 run diverges (error > 1 K)", float(stab[-1, 1]), 1.0, ">"),
    ]
    out.figures = _heat_figs(out, base)
    return out


def _heat_figs(out: Outcome, base) -> dict:
    figs = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
    cmap = plt.get_cmap("viridis")
    nfr = len(out.arrays["times"])
    for i, fr in enumerate(out.arrays["frames"]):
        axes[0].plot(out.arrays["x"], fr, color=cmap(i / max(nfr - 1, 1)), lw=1)
    axes[0].plot(out.arrays["x"][::6], out.arrays["exact"][::6], "o", mfc="none", color="#e4572e", label="exact, t = 1 s")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("T (K)")
    axes[0].set_title("Sinusoidal decay, α = 0.01 m²/s")
    axes[0].legend()
    conv = out.arrays["conv"]
    axes[1].loglog(conv[:, 0], conv[:, 1], "o-", label="FTCS, r = 0.4")
    axes[1].loglog(conv[:, 0], conv[-1, 1] * (conv[:, 0] / conv[-1, 0]) ** 2, "k--", lw=0.8, label="slope 2")
    axes[1].set_xlabel("Δx (m)")
    axes[1].set_ylabel("relative L2 error")
    axes[1].set_title("Second-order spatial convergence")
    axes[1].legend()
    stab = out.arrays["stability"]
    axes[2].semilogy(stab[:, 0], stab[:, 1], "s-", color="#7b4b94")
    axes[2].axvline(0.5, color="k", ls="--", lw=0.8)
    axes[2].text(0.505, stab[:, 1].max() / 10, "r = 1/2", fontsize=9)
    axes[2].set_xlabel("r = αΔt/Δx²")
    axes[2].set_ylabel("max error at t = 10 s (K)")
    axes[2].set_title("Stability boundary of the explicit scheme")
    figs["heat_rod"] = fig

    frames3 = out.arrays["block_frames"]
    nt = len(out.arrays["block_t"])
    fig = plt.figure(figsize=(3.2 * nt, 6.0))
    vmax = frames3[0].max()
    n3 = frames3.shape[1]
    ax_grid = np.linspace(0, 1, n3)
    gx, gy, gz = np.meshgrid(ax_grid, ax_grid, ax_grid, indexing="ij")
    for i, (t, fr) in enumerate(zip(out.arrays["block_t"], frames3, strict=False)):
        ax = fig.add_subplot(2, nt, i + 1, projection="3d")
        # Each frame is scaled to its own peak so the shape stays visible as it cools.
        peak = float(fr.max())
        thr = base + 0.25 * (peak - base)
        sel = fr > thr
        ax.scatter(gx[sel], gy[sel], gz[sel], c=fr[sel], cmap="inferno", vmin=base, vmax=peak, s=4, alpha=0.45, linewidths=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_title(f"t = {t:.2g} s, peak {peak:.1f} K", fontsize=9)
        ax2 = fig.add_subplot(2, nt, nt + i + 1)
        im = ax2.imshow(fr[:, :, n3 // 2].T, origin="lower", extent=(0, 1, 0, 1), cmap="inferno", vmin=base, vmax=peak)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.grid(False)
        ax2.set_title("mid-plane z = 0.5 m", fontsize=9)
    _ = vmax, im
    fig.suptitle("3-D block, faces held at 300 K: a hot spot diffuses (top: region above 25 % of the excess peak; colours scaled per frame)", y=1.0)
    figs["heat_block3d"] = fig
    return figs


# ------------------------------------------------------------------ brownian
def run_brownian(cfg: dict) -> Outcome:
    d_coef = cfg.get("D", 0.1)
    dim = cfg.get("dim", 3)
    walkers = cfg.get("n_walkers", 2000)
    steps = cfg.get("n_steps", 1000)
    dt = cfg.get("dt", 0.01)
    tr = brownian.simulate(walkers, steps, dt, d_coef, dim, seed=cfg.get("seed", 0))
    fit = brownian.fit_diffusion(tr, dt)
    out = Outcome()
    out.arrays.update(t=fit["t"], msd=fit["msd"], sample_paths=tr[:, :8, :])
    out.summary = {
        "D_input": d_coef,
        "D_fit": fit["D"],
        "D_bootstrap_std": fit["D_std"],
        "slope_fit": fit["slope"],
        "slope_expected_2dD": 2 * dim * d_coef,
        "z_score": (fit["D"] - d_coef) / fit["D_std"],
    }
    out.checks.append(Check("Brownian: |D_fit - D| / bootstrap sd", abs(out.summary["z_score"]), 3.0))
    out.summary["relative_error"] = abs(fit["D"] / d_coef - 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    if dim == 3:
        axes[0].remove()
        axes[0] = fig.add_subplot(1, 2, 1, projection="3d")
        for w in range(8):
            axes[0].plot(tr[:, w, 0], tr[:, w, 1], tr[:, w, 2], lw=0.7)
    else:
        for w in range(8):
            axes[0].plot(tr[:, w, 0], tr[:, w, 1], lw=0.7)
        axes[0].set_aspect("equal")
    axes[0].set_title(f"Sample overdamped paths ({dim}-D)")
    axes[1].plot(fit["t"], fit["msd"], label="ensemble MSD")
    axes[1].plot(fit["t"], 2 * dim * d_coef * fit["t"], "k--", lw=0.9, label="2dDt")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("⟨|r(t) − r(0)|²⟩")
    axes[1].set_title(f"D fit = {fit['D']:.4f} ± {fit['D_std']:.4f} (input {d_coef})")
    axes[1].legend()
    out.figures = {"brownian": fig}
    return out


# --------------------------------------------------------------------- ising
def run_ising(cfg: dict) -> Outcome:
    dim = cfg.get("dim", 2)
    tc = ising.critical_temperature(dim)
    sizes = cfg.get("sizes", [16, 32, 64] if dim == 2 else [8, 12, 16])
    grid = cfg.get("grid", [1.5, 3.5, 0.1, 0.02, 0.2] if dim == 2 else [3.5, 5.5, 0.1, 0.02, 0.15])
    temps = ising.temperature_grid(*grid, centre=tc)
    sweeps = cfg.get("n_sweeps", 20000)
    burn = cfg.get("burn_in", 5000)
    seed = cfg.get("seed", 0)
    t_ordered, t_disordered = (1.8, 3.0) if dim == 2 else (round(0.85 * tc, 1), round(1.15 * tc, 1))
    out = Outcome()
    timing = {}
    for lsize in sizes:
        rows = []
        t0 = time.perf_counter()
        lattice = None
        for i, t in enumerate(sorted(temps)):
            # Anneal: start each temperature from the previous equilibrium state.
            run = ising.simulate(lsize, float(t), sweeps, burn, seed=seed + 100 * i + lsize, lattice=lattice, dim=dim)
            lattice = run["lattice"]
            rows.append(ising.observables(run))
            if lsize == sizes[-1]:
                if abs(t - tc) == np.min(np.abs(temps - tc)):
                    out.arrays["lattice_near_tc"] = run["lattice"]
                if abs(t - t_ordered) == np.min(np.abs(temps - t_ordered)):
                    out.arrays["lattice_ordered"] = run["lattice"]
                if abs(t - t_disordered) == np.min(np.abs(temps - t_disordered)):
                    out.arrays["lattice_disordered"] = run["lattice"]
        timing[lsize] = time.perf_counter() - t0
        for key in ("T", "e", "e_err", "abs_m", "abs_m_err", "C", "C_err", "chi", "chi_err", "binder", "binder_err"):
            out.arrays[f"{key}_L{lsize}"] = np.array([r[key] for r in rows])
    t_arr = out.arrays[f"T_L{sizes[0]}"]
    peaks = {}
    for lsize in sizes:
        peaks[lsize] = {
            "T_peak_C": float(t_arr[np.argmax(out.arrays[f"C_L{lsize}"])]),
            "T_peak_chi": float(t_arr[np.argmax(out.arrays[f"chi_L{lsize}"])]),
            "C_max": float(np.max(out.arrays[f"C_L{lsize}"])),
            "chi_max": float(np.max(out.arrays[f"chi_L{lsize}"])),
        }
    crossings = {}
    for a, b in zip(sizes[:-1], sizes[1:], strict=False):
        crossings[f"{a}-{b}"] = ising.binder_crossing(t_arr, out.arrays[f"binder_L{a}"], out.arrays[f"binder_L{b}"], centre=tc)
    # Finite-size shift of the susceptibility peak: T_peak(L) - T_c ~ a L^(-1/nu)
    # with nu = 1 (2-D, exact) or nu = 0.6300 (3-D).
    nu = 1.0 if dim == 2 else 0.6300
    xs = np.array(sizes, float) ** (-1.0 / nu)
    tp = np.array([peaks[s_]["T_peak_chi"] for s_ in sizes])
    _, _, intercept = linear_fit(xs, tp) if len(sizes) > 2 else (float("nan"), 0, float("nan"))
    lsize = sizes[-1]
    out.summary = {
        "dim": dim,
        "sizes": sizes,
        "n_temperatures": len(temps),
        "n_sweeps": sweeps,
        "burn_in": burn,
        "peaks": {str(k): v for k, v in peaks.items()},
        "binder_crossings": crossings,
        "chi_peak_extrapolated_Tc": intercept,
        "reference_Tc": tc,
        "reference_Tc_source": "Onsager (exact)" if dim == 2 else "Ferrenberg, Xu & Landau 2018 (Monte Carlo)",
        "wall_time_s": timing,
    }
    finite = [c for c in crossings.values() if c is not None]
    if finite:
        out.checks.append(Check(f"Ising {dim}-D: |Binder crossing (largest pair) - T_c| / T_c", abs(finite[-1] / tc - 1), 0.01))
    if len(sizes) > 2:
        out.checks.append(Check(f"Ising {dim}-D: |chi-peak L^(-1/nu) extrapolation - T_c| / T_c", abs(intercept / tc - 1), 0.02))
    if dim == 2:
        away = np.abs(t_arr - tc) > 0.3
        e_dev = np.abs(out.arrays[f"e_L{lsize}"][away] - ising.onsager_energy(t_arr[away]))
        e_z = float(np.max(e_dev / np.maximum(out.arrays[f"e_err_L{lsize}"][away], 1e-12)))
        low = t_arr <= 2.0
        m_dev = float(np.max(np.abs(out.arrays[f"abs_m_L{lsize}"][low] - ising.onsager_magnetisation(t_arr[low]))))
        out.summary["max_energy_deviation_over_stderr_away_from_Tc"] = e_z
        out.summary["max_abs_m_deviation_T_le_2"] = m_dev
        out.checks.append(Check(f"Ising L={lsize}: |e - e_Onsager| / stderr, max over |T - T_c| > 0.3", e_z, 5.0))
        out.checks.append(Check(f"Ising L={lsize}: max | <|m|> - m_Onsager | for T <= 2", m_dev, 0.01))
    else:
        # Universal Binder cumulant at T_c for the periodic simple-cubic lattice, U4* = 0.4655
        # (e.g. Hasenbusch, Phys. Rev. B 82, 174433, 2010), interpolated at the reference T_c.
        u_tc = float(np.interp(tc, t_arr, out.arrays[f"binder_L{lsize}"]))
        out.summary["binder_at_Tc_largest_L"] = u_tc
        out.summary["binder_universal_reference"] = 0.4655
        out.checks.append(Check(f"Ising 3-D L={lsize}: |U4(T_c) - 0.4655|", abs(u_tc - 0.4655), 0.03))
    out.figures = _ising_figs(out, sizes, t_arr, dim, tc, (t_ordered, t_disordered))
    return out


def _ising_figs(out: Outcome, sizes, t_arr, dim, tc, t_marks) -> dict:
    figs = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    tt = np.linspace(t_arr.min(), t_arr.max(), 400)
    panels = [("abs_m", "⟨|m|⟩", axes[0, 0]), ("e", "energy per spin", axes[0, 1]), ("C", "heat capacity C", axes[1, 0]), ("chi", "susceptibility χ", axes[1, 1])]
    for key, label, ax in panels:
        for lsize in sizes:
            ax.errorbar(t_arr, out.arrays[f"{key}_L{lsize}"], yerr=out.arrays[f"{key}_err_L{lsize}"], fmt="o-", ms=2.5, lw=0.8, capsize=0, label=f"L = {lsize}")
        ax.axvline(tc, color="k", ls=":", lw=0.8)
        ax.set_ylabel(label)
        ax.set_xlabel("T (J/k_B)")
    if dim == 2:
        axes[0, 0].plot(tt, ising.onsager_magnetisation(tt), "k-", lw=1.2, label="exact, L → ∞")
        axes[0, 1].plot(tt, ising.onsager_energy(tt), "k-", lw=1.2, label="Onsager, L → ∞")
        title = f"2-D Ising model: finite-size trends approach the Onsager solution (dotted: T_c = {tc:.3f})"
    else:
        title = f"3-D Ising model (simple cubic): peaks sharpen towards T_c = {tc:.4f} (dotted)"
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    figs["ising_observables" if dim == 2 else "ising3d_observables"] = fig

    fig = plt.figure(figsize=(14, 3.6))
    titles = (f"T = {t_marks[0]:g} (ordered)", "T ≈ T_c (critical)", f"T = {t_marks[1]:g} (disordered)")
    for i, (key, title) in enumerate(zip(("lattice_ordered", "lattice_near_tc", "lattice_disordered"), titles, strict=False)):
        if dim == 3:
            ax = fig.add_subplot(1, 4, i + 1, projection="3d")
            if key in out.arrays:
                lat = out.arrays[key]
                # Draw the minority spins so clusters stand out inside the cube.
                minority = -1 if lat.sum() >= 0 else 1
                idx = np.argwhere(lat == minority)
                ax.scatter(idx[:, 0], idx[:, 1], idx[:, 2], s=6, c=idx[:, 2], cmap="viridis", alpha=0.7, linewidths=0)
                n = lat.shape[0]
                ax.set_xlim(0, n)
                ax.set_ylim(0, n)
                ax.set_zlim(0, n)
                ax.set_box_aspect((1, 1, 1))
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])
            ax.set_title(title + "\nminority spins shown", fontsize=9)
        else:
            ax = fig.add_subplot(1, 4, i + 1)
            if key in out.arrays:
                ax.imshow(out.arrays[key], cmap="gray", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(title)
    ax = fig.add_subplot(1, 4, 4)
    for lsize in sizes:
        ax.errorbar(t_arr, out.arrays[f"binder_L{lsize}"], yerr=out.arrays[f"binder_err_L{lsize}"], fmt="o-", ms=2.5, lw=0.8, label=f"L = {lsize}")
    ax.axvline(tc, color="k", ls=":", lw=0.8)
    ax.set_xlim(tc - 0.3, tc + 0.3)
    ax.set_xlabel("T")
    ax.set_title("Binder cumulant crossing")
    ax.legend(fontsize=8)
    figs["ising_lattices" if dim == 2 else "ising3d_lattices"] = fig
    return figs


# ----------------------------------------------------------------- gillespie
def run_gillespie(cfg: dict) -> Outcome:
    kb = cfg.get("k_birth", 10.0)
    kd = cfg.get("k_death", 1.0)
    t_end = cfg.get("t_end", 5000.0)
    t, s = gillespie.ssa(gillespie.birth_death(kb, kd), [0], t_end, seed=cfg.get("seed", 0))
    n, p = gillespie.time_average_distribution(t, s, t_end, t_start=cfg.get("burn_in", 20.0))
    lam = kb / kd
    pois = st.poisson(lam).pmf(n)
    tv = 0.5 * float(np.abs(p - pois).sum())
    mean = float((n * p).sum())
    var = float(((n - mean) ** 2 * p).sum())
    out = Outcome()
    out.arrays.update(times=t[:2000], states=s[:2000, 0], n=n, p=p, poisson=pois)
    out.summary = {"lambda": lam, "mean": mean, "variance": var, "total_variation_vs_poisson": tv, "n_events": len(t)}
    out.checks.append(Check("Gillespie birth-death: total-variation distance to Poisson", tv, 0.03))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].step(t[:2000], s[:2000, 0], where="post", lw=0.8)
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("copy number")
    axes[0].set_title("SSA trajectory: ∅ → X → ∅")
    axes[1].bar(n, p, alpha=0.6, label="time-averaged SSA")
    axes[1].plot(n, pois, "ko-", ms=3, lw=0.8, label=f"Poisson({lam:g})")
    axes[1].set_xlabel("copy number")
    axes[1].legend()
    out.figures = {"gillespie": fig}
    return out
