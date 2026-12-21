"""Ising model on the square (2-D) and simple-cubic (3-D) lattice, Metropolis.

    H = -J sum_<ij> s_i s_j - h sum_i s_i,   s_i = +/-1,

on an L x L square or L x L x L cubic lattice with periodic boundaries. A move picks a site at
random and flips it with probability ``min(1, exp(-Delta E / k_B T))``,
``Delta E = 2 s_i (J sum_nn s_j + h)`` (4 neighbours in 2-D, 6 in 3-D).
One *sweep* is N = L^d attempts.

Observables per spin, with units J = k_B = 1:

    e = E / N,   m = M / N,
    C = N (<e^2> - <e>^2) / T^2,
    chi = N (<m^2> - <|m|>^2) / T,
    U4 = 1 - <m^4> / (3 <m^2>^2)   (Binder cumulant).

The 3-D model has no exact solution; its critical temperature from
high-precision Monte Carlo is ``T_c = 4.511523`` (Ferrenberg, Xu and Landau,
Phys. Rev. E 97, 043301, 2018), used here as the reference.

The 2-D infinite-lattice zero-field critical temperature is
``T_c = 2 / ln(1 + sqrt 2) = 2.269...`` (Onsager), and the spontaneous
magnetisation below it is ``(1 - sinh(2/T)^-4)^(1/8)`` (Yang); the exact
energy per spin is :func:`onsager_energy`.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from thermosim.core import ISING_TC, jackknife_blocks, mean_estimate

#: Critical temperature of the simple-cubic Ising model (Ferrenberg et al. 2018).
ISING_TC_3D = 4.511523


def critical_temperature(dim: int) -> float:
    return ISING_TC if dim == 2 else ISING_TC_3D


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def energy_magnetisation(s, j_coupling, h):
    """Total energy and magnetisation of a configuration."""
    lsize = s.shape[0]
    e = 0.0
    m = 0
    for i in range(lsize):
        for k in range(lsize):
            si = s[i, k]
            e -= j_coupling * si * (s[(i + 1) % lsize, k] + s[i, (k + 1) % lsize])
            e -= h * si
            m += si
    return e, m


@njit(cache=True)
def metropolis_sweeps(s, temperature, j_coupling, h, n_sweeps, record):
    """Run ``n_sweeps`` sweeps in place; return per-sweep (E, M) if ``record``."""
    lsize = s.shape[0]
    n = lsize * lsize
    beta = 1.0 / temperature
    e, m = energy_magnetisation(s, j_coupling, h)
    es = np.empty(n_sweeps if record else 0)
    ms = np.empty(n_sweeps if record else 0)
    accepted = 0
    for sweep in range(n_sweeps):
        for _ in range(n):
            i = np.random.randint(lsize)
            k = np.random.randint(lsize)
            si = s[i, k]
            nn = s[(i + 1) % lsize, k] + s[(i - 1) % lsize, k] + s[i, (k + 1) % lsize] + s[i, (k - 1) % lsize]
            de = 2.0 * si * (j_coupling * nn + h)
            if de <= 0.0 or np.random.random() < math.exp(-beta * de):
                s[i, k] = -si
                e += de
                m -= 2 * si
                accepted += 1
        if record:
            es[sweep] = e
            ms[sweep] = m
    rate = accepted / (n_sweeps * n) if n_sweeps > 0 else 0.0
    return es, ms, rate


@njit(cache=True)
def energy_magnetisation_3d(s, j_coupling, h):
    """Total energy and magnetisation of a cubic configuration."""
    lsize = s.shape[0]
    e = 0.0
    m = 0
    for i in range(lsize):
        for k in range(lsize):
            for q in range(lsize):
                si = s[i, k, q]
                e -= j_coupling * si * (s[(i + 1) % lsize, k, q] + s[i, (k + 1) % lsize, q] + s[i, k, (q + 1) % lsize])
                e -= h * si
                m += si
    return e, m


@njit(cache=True)
def metropolis_sweeps_3d(s, temperature, j_coupling, h, n_sweeps, record):
    """3-D Metropolis sweeps in place (6 nearest neighbours)."""
    lsize = s.shape[0]
    n = lsize * lsize * lsize
    beta = 1.0 / temperature
    e, m = energy_magnetisation_3d(s, j_coupling, h)
    es = np.empty(n_sweeps if record else 0)
    ms = np.empty(n_sweeps if record else 0)
    # Acceptance table for h = 0 style lookups is avoided so any field works.
    accepted = 0
    for sweep in range(n_sweeps):
        for _ in range(n):
            i = np.random.randint(lsize)
            k = np.random.randint(lsize)
            q = np.random.randint(lsize)
            si = s[i, k, q]
            nn = (
                s[(i + 1) % lsize, k, q]
                + s[(i - 1) % lsize, k, q]
                + s[i, (k + 1) % lsize, q]
                + s[i, (k - 1) % lsize, q]
                + s[i, k, (q + 1) % lsize]
                + s[i, k, (q - 1) % lsize]
            )
            de = 2.0 * si * (j_coupling * nn + h)
            if de <= 0.0 or np.random.random() < math.exp(-beta * de):
                s[i, k, q] = -si
                e += de
                m -= 2 * si
                accepted += 1
        if record:
            es[sweep] = e
            ms[sweep] = m
    rate = accepted / (n_sweeps * n) if n_sweeps > 0 else 0.0
    return es, ms, rate


def initial_lattice(lsize: int, kind: str = "random", seed: int | None = 0, dim: int = 2) -> np.ndarray:
    """``random`` (hot start) or ``up`` (cold start) spins on an L^dim lattice."""
    shape = (lsize,) * dim
    if kind == "up":
        return np.ones(shape, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1, 1], dtype=np.int64), size=shape)


def simulate(
    lsize: int,
    temperature: float,
    n_sweeps: int = 20000,
    burn_in: int = 5000,
    j_coupling: float = 1.0,
    h: float = 0.0,
    seed: int = 0,
    start: str = "up",
    lattice: np.ndarray | None = None,
    dim: int = 2,
) -> dict:
    """Equilibrate for ``burn_in`` sweeps, then record ``n_sweeps`` sweeps (2-D or 3-D)."""
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    _seed(int(seed))
    s = initial_lattice(lsize, start, seed, dim) if lattice is None else lattice.astype(np.int64).copy()
    sweep_fn = metropolis_sweeps if s.ndim == 2 else metropolis_sweeps_3d
    sweep_fn(s, temperature, j_coupling, h, burn_in, False)
    es, ms, acc = sweep_fn(s, temperature, j_coupling, h, n_sweeps, True)
    return {"E": es, "M": ms, "acceptance": acc, "lattice": s, "L": lsize, "T": temperature, "dim": s.ndim}


def observables(run: dict, n_blocks: int = 20) -> dict:
    """Per-spin averages with blocked-jackknife errors."""
    n = run["L"] ** run.get("dim", 2)
    t = run["T"]
    e = run["E"] / n
    m = run["M"] / n
    am = np.abs(m)
    data = np.column_stack([e, am, m * m, m**4])
    e_mean = mean_estimate(e)
    m_mean = mean_estimate(am)
    c, c_err = jackknife_blocks(data, lambda d: n * (np.mean(d[:, 0] ** 2) - np.mean(d[:, 0]) ** 2) / t**2, n_blocks)
    chi, chi_err = jackknife_blocks(data, lambda d: n * (np.mean(d[:, 2]) - np.mean(d[:, 1]) ** 2) / t, n_blocks)
    u4, u4_err = jackknife_blocks(data, lambda d: 1.0 - np.mean(d[:, 3]) / (3.0 * np.mean(d[:, 2]) ** 2), n_blocks)
    return {
        "T": t,
        "L": run["L"],
        "e": e_mean.mean,
        "e_err": e_mean.stderr,
        "abs_m": m_mean.mean,
        "abs_m_err": m_mean.stderr,
        "C": c,
        "C_err": c_err,
        "chi": chi,
        "chi_err": chi_err,
        "binder": u4,
        "binder_err": u4_err,
        "acceptance": run["acceptance"],
    }


def onsager_magnetisation(temperature: np.ndarray | float) -> np.ndarray:
    """Exact infinite-lattice spontaneous magnetisation (zero for T >= T_c)."""
    t = np.asarray(temperature, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 1.0 - np.sinh(2.0 / t) ** -4
        return np.where(t < ISING_TC, np.power(np.clip(val, 0.0, None), 0.125), 0.0)


def onsager_energy(temperature: np.ndarray | float) -> np.ndarray:
    """Exact infinite-lattice zero-field energy per spin (Onsager, J = 1):

    u = -coth(2b) [1 + (2/pi)(2 tanh^2(2b) - 1) K(k)],  k = 2 sinh(2b) / cosh^2(2b),

    with K the complete elliptic integral of the first kind (parameter m = k^2).
    """
    from scipy.special import ellipk

    b = 1.0 / np.asarray(temperature, dtype=float)
    k = 2.0 * np.sinh(2.0 * b) / np.cosh(2.0 * b) ** 2
    return -1.0 / np.tanh(2.0 * b) * (1.0 + 2.0 / np.pi * (2.0 * np.tanh(2.0 * b) ** 2 - 1.0) * ellipk(k * k))


def temperature_grid(
    t_min: float = 1.5, t_max: float = 3.5, coarse: float = 0.1, fine: float = 0.02, window: float = 0.2, centre: float = ISING_TC
) -> np.ndarray:
    """Coarse grid over [t_min, t_max] refined to ``fine`` within +/- window of ``centre`` (T_c)."""
    coarse_pts = np.arange(t_min, t_max + 1e-9, coarse)
    fine_pts = np.arange(centre - window, centre + window + 1e-9, fine)
    return np.unique(np.round(np.concatenate([coarse_pts, fine_pts]), 4))


def binder_crossing(t: np.ndarray, u_small: np.ndarray, u_large: np.ndarray, centre: float = ISING_TC) -> float | None:
    """Temperature where two Binder-cumulant curves cross (linear interpolation);
    the crossing nearest ``centre`` is returned."""
    diff = np.asarray(u_small) - np.asarray(u_large)
    idx = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    if idx.size == 0:
        return None
    i = idx[np.argmin(np.abs(t[idx] - centre))]
    return float(t[i] - diff[i] * (t[i + 1] - t[i]) / (diff[i + 1] - diff[i]))
