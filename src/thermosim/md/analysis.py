"""Structural and transport analysis for MD trajectories."""

from __future__ import annotations

import math

import numpy as np

from thermosim.core import linear_fit


def radial_distribution(x: np.ndarray, box: np.ndarray, r_max: float | None = None, n_bins: int = 100):
    """Radial distribution function g(r) of one periodic configuration.

    Returns (r_centres, g). Normalised so g -> 1 for an ideal gas.
    """
    box = np.asarray(box, float)
    n, d = x.shape
    if r_max is None:
        r_max = 0.5 * float(box.min())
    dr = x[:, None, :] - x[None, :, :]
    dr -= box * np.rint(dr / box)
    iu = np.triu_indices(n, 1)
    r = np.sqrt(np.sum(dr * dr, axis=-1))[iu]
    hist, edges = np.histogram(r, bins=n_bins, range=(0.0, r_max))
    centres = 0.5 * (edges[1:] + edges[:-1])
    if d == 2:
        shell = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    else:
        shell = 4.0 / 3.0 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho = n / float(np.prod(box))
    ideal = 0.5 * n * rho * shell
    return centres, hist / ideal


def mean_squared_displacement(traj: np.ndarray) -> np.ndarray:
    """MSD(t) = < |r(t) - r(0)|^2 > averaged over particles.

    ``traj`` has shape (T, N, d) and must be *unwrapped*.
    """
    disp = traj - traj[0]
    return np.mean(np.sum(disp * disp, axis=-1), axis=1)


def diffusion_coefficient(t: np.ndarray, msd: np.ndarray, dim: int, fit_from: float = 0.2):
    """D from the long-time slope of MSD = 2 d D t.

    The fit uses the last (1 - fit_from) fraction of the curve to skip the
    ballistic regime. Returns (D, standard error of D).
    """
    i0 = int(fit_from * len(t))
    slope, se, _ = linear_fit(t[i0:], msd[i0:])
    return slope / (2 * dim), se / (2 * dim)
