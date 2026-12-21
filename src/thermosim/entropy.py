"""Entropy estimators.

Three different quantities are kept apart on purpose:

* the coarse-grained spatial (Shannon) entropy ``H = -sum p_i ln p_i`` of a
  particle histogram over M equal-volume bins, with ``p_i = n_i / N``. It is a
  statistic of one configuration, not the Gibbs entropy, and it fluctuates;
* the Boltzmann entropy of a two-chamber macrostate, ``ln Omega`` with
  ``Omega = N! / (n! (N-n)!)``, computed with log-gamma to avoid overflow;
* the thermodynamic entropy change of an ideal gas,
  ``Delta S = N k_B ln(V_f / V_i)``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom


def bins_for(m: int, dim: int = 3) -> tuple[int, ...]:
    """Equal-volume bin grid with ``m`` = 2^k cells in ``dim`` dimensions.

    Factors of two are dealt out round-robin starting with x (the expansion
    axis), so M = 2 splits the box into left and right halves, M = 16 in 3-D is
    4 x 2 x 2, and M = 64 is 4 x 4 x 4 (8 x 8 in 2-D).
    """
    if m < 1 or m & (m - 1):
        raise ValueError(f"bin count {m} must be a power of two")
    counts = [1] * dim
    k = 0
    while m > 1:
        counts[k % dim] *= 2
        m //= 2
        k += 1
    return tuple(counts)


def occupancy(positions: np.ndarray, box: tuple[float, ...], bins: tuple[int, ...]) -> np.ndarray:
    """Counts n_i of particles in a grid of equal-volume bins (any dimension)."""
    flat = np.zeros(positions.shape[0], dtype=np.int64)
    for k, (length, nb) in enumerate(zip(box, bins, strict=True)):
        ik = np.clip((positions[:, k] / length * nb).astype(np.int64), 0, nb - 1)
        flat = flat * nb + ik
    return np.bincount(flat, minlength=int(np.prod(bins)))


def shannon_entropy(counts: np.ndarray) -> float:
    """H = -sum p_i ln p_i with p_i = n_i / N (empty bins contribute 0)."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-np.sum(p * np.log(p)))


def spatial_entropy(positions: np.ndarray, box: tuple[float, ...], m: int) -> tuple[float, float]:
    """Coarse-grained spatial entropy H and its normalised form H / ln M."""
    counts = occupancy(positions, box, bins_for(m, len(box)))
    h = shannon_entropy(counts)
    return h, h / math.log(m)


def log_multiplicity(n_total: int, n_left) -> np.ndarray:
    """ln Omega for Omega = N! / (n! (N-n)!), via log-gamma (no overflow)."""
    n_left = np.asarray(n_left, dtype=float)
    return gammaln(n_total + 1.0) - gammaln(n_left + 1.0) - gammaln(n_total - n_left + 1.0)


def ideal_gas_entropy_change(n: int, v_initial: float, v_final: float, k_b: float = 1.0) -> float:
    """Delta S = N k_B ln(V_f / V_i) for an isothermal or free expansion."""
    return n * k_b * math.log(v_final / v_initial)


def binomial_equilibrium(n_total: int, fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium distribution of the left-chamber count: Binomial(N, f).

    Returns (n, P(n)). Mean N f, variance N f (1 - f).
    """
    n = np.arange(n_total + 1)
    return n, binom.pmf(n, n_total, fraction)


def expected_equilibrium_entropy(n_total: int, m: int, n_samples: int = 4000, seed: int = 0) -> float:
    """Mean of the histogram estimator H for N uniform particles in M bins.

    Finite N biases H below ln M (Miller-Madow bias ~ (M - 1) / (2N)); this
    returns a Monte Carlo estimate of the true expected value so measured
    equilibrium values can be compared like-for-like.
    """
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_total, np.full(m, 1.0 / m), size=n_samples)
    p = counts / n_total
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p), 0.0)
    return float(np.mean(-terms.sum(axis=1)))
