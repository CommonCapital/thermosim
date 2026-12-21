"""Research question: emergence of irreversibility.

How do particle number, coarse-graining resolution and interactions affect
the apparent direction of entropy evolution?

Setup. N particles start on a jittered lattice (FCC in 3-D, square in 2-D)
filling the left half, a cube of side L, of a walled box 2L x L x L
(3-D is the default; ``dim: 2`` gives 2L x L), at density rho_0 in that half. Two
models share density and total energy:

* ``lj``: Lennard-Jones gas (velocity Verlet, specular walls);
* ``ideal``: non-interacting gas, same initial positions, velocities scaled
  so its kinetic energy equals the LJ total energy K + U.

Measurements.

1. H_M(t) / ln M for M = 2, 16, 64 over several seeds.
2. Apparent direction: the fraction of observed decreases of H between
   successive observations, as a function of the observation interval,
   during the approach to equilibrium and at equilibrium.
3. Estimator bias and physical fluctuations: the equilibrium mean and spread
   of H against those of N independent uniform particles (multinomial).
4. Velocity reversal at t_rev: integrate back for the same time and measure
   the return error ||r(2 t_rev) - r(0)||_rms / a (a = rho_0^(-1/d), the
   mean interparticle spacing), with and without a position perturbation
   delta at reversal.

Interpretation keeps three effects apart: physical fluctuations (finite N),
estimator bias (finite N per bin) and numerical irreversibility (rounding
amplified by chaotic collisions).
"""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np

from thermosim import entropy, gas
from thermosim.core import make_rng
from thermosim.experiments.common import Check, Outcome
from thermosim.md import MDSystem, initial_lattice, maxwell_velocities


def _setup(n: int, rho0: float, t0: float, seed: int, dim: int = 3):
    rng = make_rng(seed)
    side = (n / rho0) ** (1.0 / dim)
    box = np.full(dim, side)
    box[0] = 2.0 * side
    x = initial_lattice(n, np.zeros(dim), np.full(dim, side), 0.05, rng)
    v = maxwell_velocities(n, dim, t0, rng)
    lj = MDSystem(x.copy(), v.copy(), box, periodic=False)
    e_total = lj.total_energy
    if e_total <= 0:
        raise ValueError("LJ gas is bound (E <= 0); raise the initial temperature")
    v_ideal = v * math.sqrt(e_total / lj.kinetic)
    spacing = rho0 ** (-1.0 / dim)
    return lj, gas.GasState(x.copy(), v_ideal, tuple(float(b) for b in box)), box, e_total, spacing


def _entropies(x, box, bins):
    return [entropy.shannon_entropy(entropy.occupancy(x, tuple(box), entropy.bins_for(m, len(box)))) for m in bins]


def _evolve(model, sys_or_state, dt, n_steps, rec, bins, box):
    """Advance either model; return (t, H array (T, len(bins)), positions, velocities)."""
    hs = []
    if model == "lj":
        s = sys_or_state
        hs.append(_entropies(s.x, box, bins))
        for i in range(1, n_steps + 1):
            s.step(dt)
            if i % rec == 0:
                hs.append(_entropies(s.x, box, bins))
        return np.array(hs), s.x.copy(), s.v.copy()
    st = sys_or_state
    x, v = st.x.copy(), st.v.copy()
    hs.append(_entropies(x, box, bins))
    for i in range(1, n_steps + 1):
        xn = x + v * dt
        for k, length in enumerate(box):
            xk, vk, _, _ = gas.reflect(xn[:, k], v[:, k], length)
            xn[:, k] = xk
            v[:, k] = vk
        x = xn
        if i % rec == 0:
            hs.append(_entropies(x, box, bins))
    return np.array(hs), x, v


def _decrease_fraction(h: np.ndarray, stride: int) -> float:
    sub = h[::stride]
    d = np.diff(sub)
    return float(np.mean(d < 0)) if d.size else float("nan")


def run(cfg: dict) -> Outcome:
    ns = cfg.get("n_particles", [100, 400, 1600])
    bins = cfg.get("bins", [2, 16, 64])
    rho0 = cfg.get("density_left", 0.3)
    t0 = cfg.get("temperature", 1.0)
    dt = cfg.get("dt", 0.004)
    seeds = cfg.get("n_seeds", 5)
    crossings = cfg.get("crossings", 2.0)
    rec_dt = cfg.get("record_dt", 0.2)
    strides = cfg.get("observation_strides", [1, 2, 5, 10, 25, 50])
    rev_cfg = cfg.get("reversal", {})
    dim = cfg.get("dim", 3)
    out = Outcome()
    rec = max(1, int(round(rec_dt / dt)))
    results = {}
    t_wall = time.perf_counter()
    for n in ns:
        for model in ("ideal", "lj"):
            curves = []
            for s in range(seeds):
                lj, st0, box, e_tot, _ = _setup(n, rho0, t0, cfg.get("seed", 0) + 17 * s + n, dim)
                speed = math.sqrt(2.0 * e_tot / n)  # rms speed at matched energy (m = 1)
                t_end = crossings * box[0] / speed
                n_steps = int(round(t_end / dt / rec)) * rec
                h, _, _ = _evolve(model, lj if model == "lj" else st0, dt, n_steps, rec, bins, box)
                curves.append(h)
            m = min(len(c) for c in curves)
            curves = np.array([c[:m] for c in curves])  # (seeds, T, bins)
            t = np.arange(m) * rec * dt
            results[(model, n)] = {"t": t, "H": curves, "t_end": t_end, "box": box, "speed": speed}
            out.arrays[f"t_{model}_N{n}"] = t
            out.arrays[f"H_{model}_N{n}"] = curves
    # Apparent direction, bias and fluctuations.
    summary_runs = {}
    for (model, n), r in results.items():
        h = r["H"]
        t = r["t"]
        row = {"t_end": r["t_end"], "rms_speed": r["speed"]}
        for b, m in enumerate(bins):
            hm = h[:, :, b] / math.log(m)
            mean_curve = hm.mean(axis=0)
            eq_mask = t > 0.5 * t[-1]
            eq_vals = hm[:, eq_mask]
            hit = np.where(mean_curve >= 0.9 * eq_vals.mean())[0]
            t90 = float(t[hit[0]]) if hit.size else float("nan")
            appr = t <= t90 if hit.size else np.ones_like(t, bool)
            exp_mean = entropy.expected_equilibrium_entropy(n, m, 2000, seed=3) / math.log(m)
            rng = make_rng(4)
            cnt = rng.multinomial(n, np.full(m, 1 / m), size=2000) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                hh = -np.where(cnt > 0, cnt * np.log(cnt), 0).sum(axis=1) / math.log(m)
            row[f"M{m}"] = {
                "t90": t90,
                "H_eq_mean": float(eq_vals.mean()),
                "H_eq_std": float(eq_vals.std()),
                "H_eq_expected_uniform": exp_mean,
                "H_eq_std_expected_uniform": float(hh.std()),
                "bias_ln_M_minus_H": float(1 - eq_vals.mean()),
                "decrease_fraction_approach": {str(s_): float(np.mean([_decrease_fraction(hm[k, appr], s_) for k in range(hm.shape[0])])) for s_ in strides},
                "decrease_fraction_equilibrium": {str(s_): float(np.mean([_decrease_fraction(hm[k, eq_mask], s_) for k in range(hm.shape[0])])) for s_ in strides},
            }
        summary_runs[f"{model}_N{n}"] = row

    # Velocity reversal.
    n_rev = rev_cfg.get("n_particles", 400)
    fracs = rev_cfg.get("t_rev_fractions", [0.05, 0.1, 0.25, 0.5, 1.0])
    deltas = rev_cfg.get("perturbations", [0.0, 1e-10, 1e-6])
    rev = {}
    for model in ("ideal", "lj"):
        for delta in deltas:
            errs = []
            for f in fracs:
                lj, st0, box, e_tot, spacing = _setup(n_rev, rho0, t0, rev_cfg.get("seed", 99), dim)
                speed = math.sqrt(2.0 * e_tot / n_rev)
                n_steps = max(1, int(round(f * box[0] / speed / dt)))
                x_init = lj.x.copy()
                if model == "lj":
                    _evolve("lj", lj, dt, n_steps, n_steps, bins[:1], box)
                    lj.x += delta * make_rng(7).standard_normal(lj.x.shape)
                    lj.v *= -1.0
                    lj.f, lj.potential, lj.virial = lj.compute_forces()
                    _evolve("lj", lj, dt, n_steps, n_steps, bins[:1], box)
                    xf = lj.x
                else:
                    _, x1, v1 = _evolve("ideal", st0, dt, n_steps, n_steps, bins[:1], box)
                    x1 = x1 + delta * make_rng(7).standard_normal(x1.shape)
                    back = gas.GasState(x1, -v1, st0.box)
                    _, xf, _ = _evolve("ideal", back, dt, n_steps, n_steps, bins[:1], box)
                err = float(np.sqrt(np.mean(np.sum((xf - x_init) ** 2, axis=1))) / spacing)
                errs.append(err)
            rev[(model, delta)] = errs
            out.arrays[f"reversal_{model}_delta{delta:g}"] = np.array(errs)
    out.arrays["reversal_fractions"] = np.array(fracs)

    out.summary = {
        "setup": {"dim": dim, "density_left": rho0, "initial_temperature": t0, "dt": dt, "n_seeds": seeds, "crossings": crossings, "bins": bins},
        "runs": summary_runs,
        "reversal": {
            "n_particles": n_rev,
            "t_rev_over_crossing_time": fracs,
            "rms_return_error_over_spacing": {f"{m}_delta{d:g}": v for (m, d), v in rev.items()},
        },
        "wall_time_s": time.perf_counter() - t_wall,
    }
    # Sanity checks on the study itself (not research outcomes).
    out.checks.append(Check("irreversibility: ideal-gas unperturbed reversal error (mean spacings)", max(rev[("ideal", 0.0)]), 1e-6))
    if ("lj", 0.0) in rev:
        out.checks.append(Check("irreversibility: LJ unperturbed reversal at shortest t_rev (mean spacings)", rev[("lj", 0.0)][0], 1e-3))
    out.figures = _figs(out, results, ns, bins, fracs, deltas, rev, summary_runs, strides)
    return out


def _figs(out, results, ns, bins, fracs, deltas, rev, runs, strides) -> dict:
    figs = {}
    fig, axes = plt.subplots(2, len(bins), figsize=(4.3 * len(bins), 6), sharex=False)
    for row, model in enumerate(("ideal", "lj")):
        for b, m in enumerate(bins):
            ax = axes[row, b]
            for n in ns:
                r = results[(model, n)]
                hm = r["H"][:, :, b] / math.log(m)
                ax.plot(r["t"] / r["t_end"], hm[0], lw=0.6, alpha=0.9, label=f"N = {n}")
            ax.axhline(1, color="k", lw=0.6, ls="--")
            ax.set_title(f"{'ideal gas' if model == 'ideal' else 'Lennard-Jones gas'}, M = {m}")
            if row == 1:
                ax.set_xlabel("t / t_end  (t_end = two box crossings at the mean speed)")
            if b == 0:
                ax.set_ylabel("H / ln M (one seed)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Single-run coarse-grained entropy ({len(results[('lj', ns[0])]['box'])}-D): small N and fine bins fluctuate visibly", y=1.0)
    fig.tight_layout()
    figs["irrev_entropy"] = fig

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for model, ls in (("ideal", "--"), ("lj", "-")):
        for n in ns:
            frac = [runs[f"{model}_N{n}"]["M16"]["decrease_fraction_approach"][str(s)] for s in strides]
            axes[0].plot(strides, frac, ls, marker="o", ms=3, label=f"{model}, N = {n}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("observation interval (records of 0.2 time units)")
    axes[0].set_ylabel("fraction of observed ΔH < 0")
    axes[0].set_title("Approach to equilibrium, M = 16")
    axes[0].legend(fontsize=7, ncol=2)
    for model, mk in (("ideal", "s"), ("lj", "o")):
        for m in bins:
            sd = [runs[f"{model}_N{n}"][f"M{m}"]["H_eq_std"] for n in ns]
            sd_exp = [runs[f"{model}_N{n}"][f"M{m}"]["H_eq_std_expected_uniform"] for n in ns]
            line = axes[1].loglog(ns, sd, mk, ls="-" if model == "lj" else "--", label=f"{model}, M = {m}")[0]
            if model == "lj":
                axes[1].loglog(ns, sd_exp, ":", color=line.get_color(), lw=0.8)
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("std of H / ln M at equilibrium")
    axes[1].set_title("Fluctuations (dotted: independent uniform particles)")
    axes[1].legend(fontsize=7, ncol=2)
    for (model, delta), errs in rev.items():
        axes[2].semilogy(fracs, np.maximum(errs, 1e-17), "o-" if model == "lj" else "s--", ms=3, label=f"{model}, δ = {delta:g}")
    axes[2].set_xlabel("reversal time / crossing time")
    axes[2].set_ylabel("rms return error / mean spacing")
    axes[2].set_title("Velocity reversal: chaos amplifies tiny errors")
    axes[2].legend(fontsize=7)
    figs["irrev_analysis"] = fig
    return figs
