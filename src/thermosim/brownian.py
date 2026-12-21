"""Overdamped Brownian motion.

Each step adds an independent Gaussian displacement,

    Delta r = sqrt(2 D dt) xi,   xi ~ N(0, I_d),

so the mean squared displacement grows as <|r(t) - r(0)|^2> = 2 d D t.
"""

from __future__ import annotations

import numpy as np

from thermosim.core import linear_fit, make_rng


def simulate(n_walkers: int, n_steps: int, dt: float, diffusion: float, dim: int = 2, seed: int | None = 0) -> np.ndarray:
    """Trajectories of shape (n_steps + 1, n_walkers, dim), all starting at 0."""
    rng = make_rng(seed)
    steps = rng.standard_normal((n_steps, n_walkers, dim)) * np.sqrt(2.0 * diffusion * dt)
    traj = np.zeros((n_steps + 1, n_walkers, dim))
    np.cumsum(steps, axis=0, out=traj[1:])
    return traj


def msd(traj: np.ndarray) -> np.ndarray:
    """Ensemble MSD(t) over walkers."""
    disp = traj - traj[0]
    return np.mean(np.sum(disp * disp, axis=-1), axis=1)


def fit_diffusion(traj: np.ndarray, dt: float) -> dict:
    """Fit MSD slope, and give a walker-bootstrap uncertainty on D.

    Returns the slope, D = slope / (2 d), and the standard deviation of D
    across 200 bootstrap resamples of walkers (the regression standard error
    is too small because MSD points are strongly correlated in time).
    """
    n_t, n_w, d = traj.shape
    t = np.arange(n_t) * dt
    m = msd(traj)
    slope, _, _ = linear_fit(t, m)
    rng = make_rng(12345)
    disp2 = np.sum((traj - traj[0]) ** 2, axis=-1)  # (T, W)
    boots = np.empty(200)
    for b in range(200):
        idx = rng.integers(0, n_w, n_w)
        s, _, _ = linear_fit(t, disp2[:, idx].mean(axis=1))
        boots[b] = s / (2 * d)
    return {"t": t, "msd": m, "slope": slope, "D": slope / (2 * d), "D_std": float(boots.std(ddof=1))}
