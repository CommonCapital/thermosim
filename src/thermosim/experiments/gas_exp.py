"""Stage 1 experiment: ideal-gas free expansion and entropy."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as st

from thermosim import entropy, gas
from thermosim.core import mean_estimate
from thermosim.experiments.common import Check, Outcome


def run(cfg: dict) -> Outcome:
    ns = cfg.get("n_particles", [100, 500, 2000])
    seeds = cfg.get("n_seeds", 20)
    box = tuple(cfg.get("box", [20.0, 10.0, 10.0]))
    dt = cfg.get("dt", 0.01)
    t_end = cfg.get("t_end", 200.0)
    t_eq = cfg.get("t_equilibrium", 40.0)
    sample_every = cfg.get("sample_every", 10.0)
    bins = tuple(cfg.get("bins", [2, 16, 64]))
    temperature = cfg.get("temperature", 1.0)
    base_seed = cfg.get("seed", 0)
    n_steps = int(round(t_end / dt))
    rec = max(1, int(round(0.5 / dt)))

    out = Outcome()
    per_n = {}
    for n in ns:
        h_curves = {m: [] for m in bins}
        nleft_curves = []
        samples = []
        pressures, p_ideal = [], []
        t_rec = None
        snaps = None
        for s in range(seeds):
            st0 = gas.initial_state(n, box, temperature, seed=base_seed + 1000 * n + s)
            r = gas.free_expansion(
                st0, dt, n_steps, rec, bins, snapshot_times=(0.0, 5.0, 15.0, t_end) if s == 0 else (), pressure_after=t_eq
            )
            t_rec = r.t
            for m in bins:
                h_curves[m].append(r.entropy[m])
            nleft_curves.append(r.n_left)
            # Equilibrium samples spaced by `sample_every` (about half a box crossing).
            idx = np.where((r.t >= t_eq) & (np.isclose(np.mod(r.t - t_eq, sample_every), 0.0, atol=1e-6)))[0]
            samples.append(r.n_left[idx])
            pressures.append(r.pressure)
            p_ideal.append(r.pressure_ideal)
            if s == 0:
                snaps = r.snapshots
        samples = np.concatenate(samples).astype(float)
        mean_est = mean_estimate(samples, correlated=True)
        var = float(samples.var(ddof=1))
        k = samples.size
        var_ci = ((k - 1) * var / st.chi2.ppf(0.975, k - 1), (k - 1) * var / st.chi2.ppf(0.025, k - 1))
        h = {m: np.array(v) for m, v in h_curves.items()}
        late = t_rec >= t_eq
        h_eq = {m: float(h[m][:, late].mean()) for m in bins}
        h_expect = {m: entropy.expected_equilibrium_entropy(n, m, 2000, seed=1) for m in bins}
        ln_omega_change = float(entropy.log_multiplicity(n, n // 2) - entropy.log_multiplicity(n, n))
        per_n[n] = {
            "occupancy_mean": mean_est.mean,
            "occupancy_mean_ci": [mean_est.ci_low, mean_est.ci_high],
            "occupancy_mean_expected": n / 2,
            "occupancy_var": var,
            "occupancy_var_ci95": list(var_ci),
            "occupancy_var_expected": n / 4,
            "n_samples": int(k),
            "pressure_wall": float(np.mean(pressures)),
            "pressure_wall_sem": float(np.std(pressures, ddof=1) / math.sqrt(len(pressures))),
            "pressure_ideal_NkT_over_A": float(np.mean(p_ideal)),
            "delta_S_thermo_over_kB": entropy.ideal_gas_entropy_change(n, 0.5, 1.0),
            "delta_ln_omega_two_chamber": ln_omega_change,
            "N_times_delta_H2": float(n * (h_eq[2] - h[2][:, 0].mean())),
            "H_equilibrium": {str(m): h_eq[m] for m in bins},
            "H_expected_finite_N": {str(m): h_expect[m] for m in bins},
            "H_ln_M": {str(m): math.log(m) for m in bins},
        }
        out.arrays[f"t_N{n}"] = t_rec
        for m in bins:
            out.arrays[f"H{m}_N{n}"] = h[m]
        out.arrays[f"n_left_N{n}"] = np.array(nleft_curves)
        out.arrays[f"samples_N{n}"] = samples
        if snaps is not None:
            for ts, xs in snaps.items():
                out.arrays[f"snapshot_N{n}_t{ts:g}"] = xs

        rel_mean = abs(mean_est.mean - n / 2) / (n / 2)
        out.checks.append(
            Check(f"free expansion N={n}: |mean occupancy - N/2| / (N/2)", rel_mean, 4 * math.sqrt(n / 4 / k) / (n / 2) + 1e-12, note="threshold = 4 standard errors")
        )
        out.checks.append(
            Check(
                f"free expansion N={n}: variance / (N/4) inside 99.9% chi-square band",
                abs(var / (n / 4) - 1.0),
                max(1.0 - st.chi2.ppf(0.0005, k - 1) / (k - 1), st.chi2.ppf(0.9995, k - 1) / (k - 1) - 1.0),
            )
        )
        rel_p = abs(per_n[n]["pressure_wall"] / per_n[n]["pressure_ideal_NkT_over_A"] - 1)
        out.checks.append(Check(f"free expansion N={n}: wall pressure vs N k T / A", rel_p, 0.05))

    out.summary = {"per_N": {str(n): v for n, v in per_n.items()}, "n_seeds": seeds, "box": list(box)}
    out.figures = _figures(out, ns, bins, box, t_eq)
    return out


def _figures(out: Outcome, ns, bins, box, t_eq) -> dict:
    figs = {}
    n_big = ns[-1]
    snaps = sorted((float(k.split("_t")[-1]), k) for k in out.arrays if k.startswith(f"snapshot_N{n_big}_"))
    if snaps:
        three_d = len(box) == 3
        fig = plt.figure(figsize=(3.6 * len(snaps), 3.0 if three_d else 2.0))
        for i, (ts, key) in enumerate(snaps):
            x = out.arrays[key]
            col = np.where(x[:, 0] < box[0] / 2, "#2a6fdb", "#e4572e")
            if three_d:
                ax = fig.add_subplot(1, len(snaps), i + 1, projection="3d")
                ax.scatter(x[:, 0], x[:, 1], x[:, 2], s=1.2, c=col, linewidths=0, depthshade=True)
                ax.set_xlim(0, box[0])
                ax.set_ylim(0, box[1])
                ax.set_zlim(0, box[2])
                ax.set_box_aspect(tuple(float(b) for b in box))
                ax.view_init(elev=18, azim=-60)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.set_zticklabels([])
            else:
                ax = fig.add_subplot(1, len(snaps), i + 1)
                ax.scatter(x[:, 0], x[:, 1], s=1.5, c=col, linewidths=0)
                ax.axvline(box[0] / 2, color="k", lw=0.6, ls=":")
                ax.set_xlim(0, box[0])
                ax.set_ylim(0, box[1])
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
            ax.set_title(f"t = {ts:g}")
        fig.suptitle(f"Free expansion in {len(box)}-D, N = {n_big}: the partition is removed at t = 0", y=1.02)
        figs["gas_snapshots"] = fig

    fig, axes = plt.subplots(1, len(bins), figsize=(4.2 * len(bins), 3.2), sharey=False)
    for ax, m in zip(np.atleast_1d(axes), bins, strict=False):
        for n in ns:
            t = out.arrays[f"t_N{n}"]
            h = out.arrays[f"H{m}_N{n}"] / math.log(m)
            mu = h.mean(axis=0)
            sd = h.std(axis=0)
            line = ax.plot(t, mu, label=f"N = {n}")[0]
            ax.fill_between(t, mu - sd, mu + sd, color=line.get_color(), alpha=0.2, lw=0)
        ax.axhline(1.0, color="k", lw=0.7, ls="--")
        ax.set_title(f"M = {m} bins")
        ax.set_xlabel("time (reduced)")
        ax.set_xscale("symlog", linthresh=1.0)
    np.atleast_1d(axes)[0].set_ylabel("H / ln M  (mean ± 1 sd over seeds)")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Coarse-grained spatial entropy rises and saturates below ln M (finite-N bias)", y=1.02)
    figs["gas_entropy"] = fig

    fig, axes = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.0))
    for ax, n in zip(np.atleast_1d(axes), ns, strict=False):
        smp = out.arrays[f"samples_N{n}"]
        k, p = entropy.binomial_equilibrium(n)
        sd = math.sqrt(n / 4)
        edges = np.arange(int(n / 2 - 5 * sd), int(n / 2 + 5 * sd) + 2) - 0.5
        if len(edges) > 60:
            edges = np.linspace(edges[0], edges[-1], 41)
        ax.hist(smp, bins=edges, density=True, alpha=0.6, label="simulation")
        width = edges[1] - edges[0]
        sel = (k >= edges[0]) & (k <= edges[-1])
        ax.plot(k[sel], p[sel], color="#e4572e", lw=1.5, label="Binomial(N, 1/2)")
        ax.set_title(f"N = {n}")
        ax.set_xlabel("particles in left half")
        _ = width
    np.atleast_1d(axes)[0].set_ylabel("probability")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Equilibrium occupancy matches the binomial distribution", y=1.03)
    figs["gas_occupancy"] = fig
    return figs
