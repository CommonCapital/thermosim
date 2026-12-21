"""Stage 2-3 experiments: NVE Lennard-Jones and Nose-Hoover NVT."""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as st

from thermosim.core import linear_fit, mean_estimate
from thermosim.experiments.common import Check, Outcome
from thermosim.md import forces_direct, make_lj_system, radial_distribution


def _drift(out: dict) -> tuple[float, float, float]:
    """Max relative energy deviation, relative drift slope per unit time, and the energy scale.

    The scale is max(|E0|, <K>), so a total energy near zero cannot inflate the ratio."""
    e = out["total"]
    scale = max(abs(e[0]), float(out["kinetic"].mean()))
    max_dev = float(np.abs(e - e[0]).max() / scale)
    slope, _, _ = linear_fit(out["t"], e / scale)
    return max_dev, float(slope), scale


def run_nve(cfg: dict) -> Outcome:
    n = cfg.get("n_particles", 256)
    rho = cfg.get("density", 0.6)
    temp = cfg.get("temperature", 1.0)
    dim = cfg.get("dim", 3)
    steps = cfg.get("n_steps", 10000)
    dts = cfg.get("timesteps", [0.001, 0.002, 0.004])
    seed = cfg.get("seed", 1)
    method = cfg.get("method", "verlet")
    out = Outcome()
    rows = {}
    for dt in dts:
        s = make_lj_system(n, rho, temp, dim, seed=seed, method=method)
        t0 = time.perf_counter()
        rec = s.run(dt, steps, record_every=max(1, steps // 1000))
        wall = time.perf_counter() - t0
        max_dev, slope, scale = _drift(rec)
        half = len(rec["t"]) // 2
        p_est = mean_estimate(rec["pressure"][half:])
        t_est = mean_estimate(rec["temperature"][half:])
        rows[dt] = {
            "max_rel_energy_deviation": max_dev,
            "rel_energy_drift_per_time": slope,
            "energy_scale": scale,
            "E0": float(rec["total"][0]),
            "mean_temperature": t_est.mean,
            "mean_temperature_err": t_est.stderr,
            "virial_pressure": p_est.mean,
            "virial_pressure_err": p_est.stderr,
            "wall_time_s": wall,
            "steps_per_s": steps / wall,
            "neighbour_rebuilds": s.n_rebuilds,
        }
        for k in ("t", "kinetic", "potential", "total", "temperature", "pressure"):
            out.arrays[f"{k}_dt{dt:g}"] = rec[k]
        if dt == dts[len(dts) // 2]:
            r, g = radial_distribution(s.x, s.box, n_bins=120)
            out.arrays["rdf_r"], out.arrays["rdf_g"] = r, g
            out.arrays["final_positions"] = s.x - s.box * np.floor(s.x / s.box)
            out.arrays["box"] = s.box.copy()
            # Force check: neighbour-list forces against the direct O(N^2) sum.
            f_dir, u_dir, w_dir = forces_direct(s.x, s.box, True, s.rc)
            f_nb, u_nb, w_nb = s.compute_forces()
            ferr = float(np.abs(f_nb - f_dir).max() / np.abs(f_dir).max())
            rows["force_check"] = {"max_rel_force_error": ferr, "energy_diff": abs(u_nb - u_dir), "virial_diff": abs(w_nb - w_dir)}
    # Order of the energy error with dt.
    devs = np.array([rows[dt]["max_rel_energy_deviation"] for dt in dts])
    order = float(np.polyfit(np.log(dts), np.log(devs), 1)[0]) if len(dts) > 1 else float("nan")

    # Cost of each force route.
    timing = {}
    for m in ("direct", "cells", "verlet"):
        s = make_lj_system(n, rho, temp, dim, seed=seed, method=m)
        s.run(0.002, 20, 20)  # JIT warm-up
        t0 = time.perf_counter()
        s.run(0.002, cfg.get("timing_steps", 2000), 1000)
        timing[m] = cfg.get("timing_steps", 2000) / (time.perf_counter() - t0)

    out.summary = {
        "n": n,
        "density": rho,
        "temperature": temp,
        "dim": dim,
        "n_steps": steps,
        "per_dt": {f"{dt:g}": rows[dt] for dt in dts},
        "force_check": rows.get("force_check", {}),
        "energy_error_order_in_dt": order,
        "steps_per_second_by_method": timing,
    }
    ref_dt = 0.002 if 0.002 in dts else dts[0]
    out.checks.append(Check(f"NVE LJ: max relative energy deviation over {steps} steps (dt={ref_dt:g})", rows[ref_dt]["max_rel_energy_deviation"], 1e-3))
    out.checks.append(Check("NVE LJ: neighbour-list vs direct force, max relative error", rows["force_check"]["max_rel_force_error"], 1e-10))
    if len(dts) > 1:
        out.checks.append(Check("NVE LJ: energy error order in dt (expect ~2)", abs(order - 2.0), 0.5))
    out.figures = _nve_figs(out, dts, rows)
    return out


def _nve_figs(out: Outcome, dts, rows) -> dict:
    figs = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ref = dts[len(dts) // 2]
    t = out.arrays[f"t_dt{ref:g}"]
    axes[0].plot(t, out.arrays[f"kinetic_dt{ref:g}"], label="kinetic K")
    axes[0].plot(t, out.arrays[f"potential_dt{ref:g}"], label="potential U")
    axes[0].plot(t, out.arrays[f"total_dt{ref:g}"], label="total E", color="k")
    axes[0].set_xlabel("time (reduced)")
    axes[0].set_ylabel("energy (ε)")
    axes[0].set_title(f"NVE energies, dt = {ref:g}")
    axes[0].legend(loc="center right")
    for dt in dts:
        e = out.arrays[f"total_dt{dt:g}"]
        scale = rows[dt]["energy_scale"]
        axes[1].plot(out.arrays[f"t_dt{dt:g}"], (e - e[0]) / scale, label=f"dt = {dt:g}", lw=0.9)
    axes[1].set_xlabel("time (reduced)")
    axes[1].set_ylabel("(E − E₀) / max(|E₀|, ⟨K⟩)")
    axes[1].set_title("Energy conservation: error falls as dt²")
    axes[1].legend()
    figs["md_energy"] = fig

    x = out.arrays["final_positions"]
    box = out.arrays["box"]
    fig = plt.figure(figsize=(9.5, 3.8))
    if x.shape[1] == 3:
        ax0 = fig.add_subplot(1, 2, 1, projection="3d")
        ax0.scatter(x[:, 0], x[:, 1], x[:, 2], s=60, c=x[:, 2], cmap="viridis", edgecolors="k", linewidths=0.3, depthshade=True)
        ax0.set_zlim(0, box[2])
        ax0.set_box_aspect(tuple(float(b) for b in box))
        ax0.view_init(elev=20, azim=-55)
    else:
        ax0 = fig.add_subplot(1, 2, 1)
        ax0.scatter(x[:, 0], x[:, 1], s=28, c="#2a6fdb", edgecolors="k", linewidths=0.3)
        ax0.set_aspect("equal")
        ax0.grid(False)
    ax0.set_xlim(0, box[0])
    ax0.set_ylim(0, box[1])
    ax0.set_title(f"{x.shape[1]}-D LJ system, N = {len(x)}, ρ = {out.summary.get('density', 0.6) if out.summary else 0.6:g}")
    axes = [ax0, fig.add_subplot(1, 2, 2)]
    axes[1].plot(out.arrays["rdf_r"], out.arrays["rdf_g"], color="#e4572e")
    axes[1].axhline(1, color="k", lw=0.6, ls="--")
    axes[1].set_xlabel("r (σ)")
    axes[1].set_ylabel("g(r)")
    axes[1].set_title("Radial distribution function")
    figs["md_structure"] = fig
    return figs


def run_nvt(cfg: dict) -> Outcome:
    """Nose-Hoover NVT: compare the kinetic-temperature distribution with the canonical one."""
    n = cfg.get("n_particles", 256)
    rho = cfg.get("density", 0.6)
    temp = cfg.get("temperature", 1.0)
    dim = cfg.get("dim", 3)
    dt = cfg.get("dt", 0.002)
    steps = cfg.get("n_steps", 50000)
    burn = cfg.get("burn_in", 5000)
    taus = cfg.get("tau", [0.1, 0.5, 2.0])
    seed = cfg.get("seed", 3)
    start_t = cfg.get("start_temperature", 0.5)
    out = Outcome()
    rows = {}
    f = dim * (n - 1)
    for tau in taus:
        s = make_lj_system(n, rho, start_t, dim, seed=seed, thermostat_tau=tau)
        s.thermostat.temperature = temp
        s.thermostat.q = f * temp * tau**2
        s.run(dt, burn, burn)
        s.thermostat.xi = 0.0
        rec = s.run(dt, steps, 5)
        tk = rec["temperature"]
        h = rec["extended"]
        # Canonical law for the kinetic temperature: Gamma(shape f/2, scale 2T/f).
        shape, scale = f / 2, 2 * temp / f
        est = mean_estimate(tk)
        ks = st.kstest(tk, st.gamma(shape, scale=scale).cdf)
        rows[tau] = {
            "Q": s.thermostat.q,
            "mean_T": est.mean,
            "mean_T_err": est.stderr,
            "std_T": float(tk.std()),
            "std_T_canonical": float(temp * math.sqrt(2 / f)),
            "ks_distance_vs_canonical": float(ks.statistic),
            "tau_int_T": len(tk) / est.n_eff,
            "max_rel_extended_energy_deviation": float(np.abs(h - h[0]).max() / abs(h[0])),
        }
        out.arrays[f"T_tau{tau:g}"] = tk
        out.arrays[f"t_tau{tau:g}"] = rec["t"]
    # NVE reference: same system, no thermostat.
    s = make_lj_system(n, rho, temp, dim, seed=seed)
    s.run(dt, burn, burn)
    rec = s.run(dt, steps, 5)
    out.arrays["T_nve"] = rec["temperature"]
    rows["nve"] = {"mean_T": float(rec["temperature"].mean()), "std_T": float(rec["temperature"].std())}
    out.summary = {"n": n, "dof": f, "target_T": temp, "per_tau": {f"{k:g}" if k != "nve" else k: v for k, v in rows.items()}}
    # Acceptance uses the well-coupled thermostat; weaker couplings are reported, not
    # required to pass: a single Nose-Hoover thermostat with large Q equilibrates slowly
    # and can keep a memory of its initial condition (possible non-ergodicity).
    ct = cfg.get("check_tau", min(taus))
    out.summary["check_tau"] = ct
    out.checks.append(Check(f"Nose-Hoover tau={ct:g}: |<T> - T0| / T0", abs(rows[ct]["mean_T"] / temp - 1), 0.02))
    out.checks.append(Check(f"Nose-Hoover tau={ct:g}: |std(T) / canonical std - 1|", abs(rows[ct]["std_T"] / rows[ct]["std_T_canonical"] - 1), 0.15))
    out.checks.append(Check(f"Nose-Hoover tau={ct:g}: KS distance to canonical Gamma law", rows[ct]["ks_distance_vs_canonical"], 0.05))
    out.checks.append(Check(f"Nose-Hoover tau={ct:g}: extended-energy relative deviation", rows[ct]["max_rel_extended_energy_deviation"], 1e-3))
    out.figures = _nvt_figs(out, taus, temp, f)
    return out


def _nvt_figs(out: Outcome, taus, temp, f) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for tau in taus:
        t = out.arrays[f"t_tau{tau:g}"]
        axes[0].plot(t - t[0], out.arrays[f"T_tau{tau:g}"], lw=0.6, label=f"τ = {tau:g}")
    axes[0].axhline(temp, color="k", lw=0.8, ls="--")
    axes[0].set_xlim(0, 40)
    axes[0].set_xlabel("time (reduced)")
    axes[0].set_ylabel("kinetic temperature")
    axes[0].set_title("Nose-Hoover: coupling strength sets the response")
    axes[0].legend(ncol=3)
    grid = np.linspace(temp * (1 - 5 * math.sqrt(2 / f)), temp * (1 + 5 * math.sqrt(2 / f)), 300)
    for tau in taus:
        axes[1].hist(out.arrays[f"T_tau{tau:g}"], bins=60, density=True, histtype="step", lw=1.2, label=f"NVT τ = {tau:g}")
    axes[1].hist(out.arrays["T_nve"], bins=60, density=True, histtype="stepfilled", alpha=0.25, color="#5c6670", label="NVE")
    axes[1].plot(grid, st.gamma(f / 2, scale=2 * temp / f).pdf(grid), color="k", lw=1.5, label="canonical Γ(f/2, 2T/f)")
    axes[1].set_xlabel("kinetic temperature")
    axes[1].set_title("Distribution, not just the mean")
    axes[1].legend(fontsize=8)
    return {"md_thermostat": fig}
